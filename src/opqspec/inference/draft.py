"""EXL2 autoregressive proposals and cache rollback."""

import torch


class NativeDraft:

    def __init__(self, model, cache):
        self.model, self.cache = model, cache
        self.device = model.modules[0].embedding.weight.device

    def ingest(self, input_ids):
        input_ids = input_ids.to(self.device)
        target_pos = input_ids.shape[1] - 1
        current_pos = self.cache.current_seq_len
        if current_pos < target_pos:
            delta_ids = input_ids[:, current_pos:target_pos]
            self.model.forward(delta_ids, self.cache, preprocess_only=True)
        elif current_pos > target_pos:
            self.cache.current_seq_len = target_pos

    def generate(self, input_ids, gamma):
        input_ids = input_ids.to(self.device)
        self.cache.current_seq_len = input_ids.shape[1] - 1
        next_id = input_ids[:, -1:].detach()
        draft_ids = []
        for _ in range(gamma):
            logits = self.model.forward(next_id, self.cache, last_id_only=True)
            next_id = torch.argmax(logits, dim=-1).view(-1, 1).to(self.device)
            draft_ids.append(next_id.detach())
        return torch.cat([input_ids] + draft_ids, dim=1)
