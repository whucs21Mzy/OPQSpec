"""Parallel pre-/post-verification derived from PEARL."""

import torch

from .draft import NativeDraft
from .cache import KVCacheModel


class Pipeline:

    def __init__(self, args, accelerator):
        self.args = args
        self.accelerator = accelerator
        self.accepted_per_cycle = []

    @torch.no_grad()
    def generate(self, prefix):
        if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1:
            raise ValueError("Expected one nonempty prompt")
        if self.args.gamma < 2 or self.args.max_tokens < 1:
            raise ValueError("Invalid generation window or output length")
        local_rank = self.accelerator.process_index
        device = self.accelerator.device
        if local_rank == 0:
            model_wrapper = NativeDraft(self.draft_model, self.draft_cache)
        else:
            model_wrapper = KVCacheModel(self.target_model, self.vocab_size)
        max_tokens = prefix.shape[1] + self.args.max_tokens
        (cur_mode, saved_draft_ids, n_to_verify) = ("pre-verify", None, 0)
        current_draft_acc = 0
        M = min(max(self.args.pre_verify_steps, 1), self.args.gamma - 1)
        while prefix.shape[1] < max_tokens:
            input_ids = prefix.to(device)
            torch.cuda.synchronize()
            comm_tensor = torch.zeros((2, self.args.gamma + 1), dtype=torch.long, device=device)
            if cur_mode == "pre-verify":
                micro_comm = torch.zeros((2, M), dtype=torch.long, device=device)
                if local_rank == 0:
                    model_wrapper.ingest(input_ids)
                    x_m = model_wrapper.generate(input_ids, M)
                    micro_comm[0, :] = x_m[0, -M:]
                self.accelerator.wait_for_everyone()
                gathered_m = self.accelerator.gather(micro_comm)
                d_ids_M = gathered_m[0, :M]
                if local_rank == 0:
                    optim_input = torch.cat([input_ids, d_ids_M.unsqueeze(0).to(device)], dim=1)
                    model_wrapper.ingest(optim_input)
                    x_remain = model_wrapper.generate(optim_input, self.args.gamma - M)
                    comm_tensor[0, : self.args.gamma - M] = x_remain[0, -(self.args.gamma - M) :]
                else:
                    target_input = input_ids.to(self.target_in_dev)
                    verify_tail_m = d_ids_M.unsqueeze(0).to(self.target_in_dev)
                    full_input_m = torch.cat([target_input, verify_tail_m], dim=1)
                    target_predict_m = model_wrapper.matrix_verify(full_input_m, M)
                    comm_tensor[1, :M] = target_predict_m[0, -M - 1 : -1].flatten().to(device)
            elif local_rank == 0:
                optim_input = torch.cat(
                    [input_ids, saved_draft_ids[-n_to_verify:].unsqueeze(0).to(device)], dim=1
                )
                model_wrapper.ingest(optim_input)
                x = model_wrapper.generate(optim_input, self.args.gamma)
                comm_tensor[0, : self.args.gamma] = x[0, -self.args.gamma :]
            else:
                target_input = input_ids.to(self.target_in_dev)
                verify_tail = saved_draft_ids[-n_to_verify:].unsqueeze(0).to(self.target_in_dev)
                full_input = torch.cat([target_input, verify_tail], dim=1)
                target_predict_all = model_wrapper.matrix_verify(full_input, n_to_verify)
                comm_tensor[1, :n_to_verify] = (
                    target_predict_all[0, -n_to_verify - 1 : -1].flatten().to(device)
                )
            self.accelerator.wait_for_everyone()
            gathered = self.accelerator.gather(comm_tensor)
            d_ids_remain_or_all = gathered[0, :]
            t_ids = gathered[3, :]
            if cur_mode == "pre-verify":
                n_acc_pre = 0
                for i in range(M):
                    if d_ids_M[i] == t_ids[i]:
                        n_acc_pre += 1
                    else:
                        break
                if n_acc_pre == M:
                    prefix = torch.cat([input_ids, d_ids_M.unsqueeze(0)], dim=1)
                    d_ids_remain = d_ids_remain_or_all[: self.args.gamma - M]
                    full_saved_draft_ids = torch.cat([d_ids_M, d_ids_remain])
                    (cur_mode, saved_draft_ids, n_to_verify) = (
                        "post-verify",
                        full_saved_draft_ids,
                        self.args.gamma - M,
                    )
                    if self.accelerator.is_main_process:
                        current_draft_acc += M
                else:
                    prefix = torch.cat(
                        [
                            input_ids,
                            d_ids_M[:n_acc_pre].unsqueeze(0),
                            t_ids[n_acc_pre].view(1, 1).to(device),
                        ],
                        dim=1,
                    )
                    if local_rank != 0:
                        model_wrapper.rollback(prefix.shape[1] - 1)
                    cur_mode = "pre-verify"
                    if self.accelerator.is_main_process:
                        current_draft_acc += n_acc_pre
                        self.accepted_per_cycle.append(current_draft_acc)
                        current_draft_acc = 0
            else:
                (n_acc_post, start_idx) = (0, self.args.gamma - n_to_verify)
                for i in range(n_to_verify):
                    if saved_draft_ids[start_idx + i] == t_ids[i]:
                        n_acc_post += 1
                    else:
                        break
                if n_acc_post == n_to_verify:
                    prefix = torch.cat([input_ids, saved_draft_ids[start_idx:].unsqueeze(0)], dim=1)
                    (cur_mode, saved_draft_ids, n_to_verify) = (
                        "post-verify",
                        d_ids_remain_or_all[: self.args.gamma],
                        self.args.gamma,
                    )
                else:
                    prefix = torch.cat(
                        [
                            input_ids,
                            saved_draft_ids[start_idx : start_idx + n_acc_post].unsqueeze(0),
                            t_ids[n_acc_post].view(1, 1).to(device),
                        ],
                        dim=1,
                    )
                    if local_rank != 0:
                        model_wrapper.rollback(prefix.shape[1] - 1)
                    cur_mode = "pre-verify"
                if self.accelerator.is_main_process:
                    current_draft_acc += n_acc_post
                    self.accepted_per_cycle.append(current_draft_acc)
                    current_draft_acc = 0
            torch.cuda.synchronize()
        return prefix
