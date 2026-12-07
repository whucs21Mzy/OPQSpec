"""FP-draft alignment through native EXL2 scales."""

import json
import math
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .artifacts import (
    TensorStore,
    group_indices,
    read_json,
    sha256_file,
    verify_export,
    write_json,
)
from .data import load_calibration


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("Native EXL2 alignment requires CUDA")
    return torch.device("cuda:0")


@torch.inference_mode()
def teacher_cache(config, calibration, destination):
    from transformers import AutoModelForCausalLM

    dev = require_cuda()
    if Path(destination).exists():
        raise FileExistsError(destination)
    ids, meta = load_calibration(calibration)
    k = config["calibration"]["topk"]
    model = (
        AutoModelForCausalLM.from_pretrained(
            config["fp16_draft"],
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to(dev)
        .eval()
    )
    if k > model.config.vocab_size:
        raise ValueError("topk exceeds vocabulary size")
    values = torch.empty((*ids.shape, k), dtype=torch.float16)
    indices = torch.empty((*ids.shape, k), dtype=torch.int32)
    started = time.perf_counter()
    for r in range(len(ids)):
        lp = model(ids[r : r + 1].to(dev), use_cache=False).logits[0].float().log_softmax(-1)
        v, i = lp.topk(k, dim=-1)
        if not torch.isfinite(v).all():
            raise FloatingPointError("Non-finite teacher logits")
        values[r], indices[r] = v.half().cpu(), i.int().cpu()
        print(f"teacher row {r + 1}/{len(ids)}", flush=True)
    provenance = {
        "input_ids_sha256": meta["input_ids_sha256"],
        "tokenizer_sha256": meta["tokenizer_sha256"],
        "teacher": str(Path(config["fp16_draft"]).resolve()),
        "teacher_config_sha256": sha256_file(Path(config["fp16_draft"]) / "config.json"),
        "topk": k,
        "seconds": time.perf_counter() - started,
        "mean_topk_mass": values.float().exp().sum(-1).mean().item(),
    }
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    save_file({"topv": values, "topi": indices}, str(destination))
    provenance["cache_sha256"] = sha256_file(destination)
    write_json(Path(destination).with_suffix(".json"), provenance)
    return provenance


def load_teacher(config, calibration, teacher):
    ids, data_meta = load_calibration(calibration)
    meta = read_json(Path(teacher).with_suffix(".json"))
    if (
        meta["input_ids_sha256"] != data_meta["input_ids_sha256"]
        or meta["tokenizer_sha256"] != data_meta["tokenizer_sha256"]
        or meta["teacher"] != str(Path(config["fp16_draft"]).resolve())
        or (
            meta["teacher_config_sha256"] != sha256_file(Path(config["fp16_draft"]) / "config.json")
        )
        or (meta["topk"] != config["calibration"]["topk"])
        or (meta["cache_sha256"] != sha256_file(teacher))
    ):
        raise ValueError("Teacher cache belongs to different data, tokenizer, teacher, or topk")
    labels = load_file(str(teacher))
    if (
        labels["topv"].shape != (*ids.shape, meta["topk"])
        or labels["topi"].shape != labels["topv"].shape
    ):
        raise ValueError("Teacher cache has incorrect dimensions")
    return (ids, data_meta, labels, meta)


class NativeScaleFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, log_scale, layer):
        layer.set_scales(log_scale)
        w = layer.reconstruct()
        y = x @ w
        if layer.bias is not None:
            y = y + layer.bias
        ctx.layer = layer
        ctx.save_for_backward(x, log_scale)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, log_scale = ctx.saved_tensors
        layer = ctx.layer
        layer.set_scales(log_scale)
        w = layer.reconstruct()
        grad_x = grad_out @ w.T
        # dL/dlog(s_g) = sum_{i in g,t} x[t,i] * dL/dx[t,i].
        per_input = torch.zeros(x.shape[-1], dtype=torch.float32, device=x.device)
        a, b = x.reshape(-1, x.shape[-1]), grad_x.reshape(-1, x.shape[-1])
        for start in range(0, len(a), 256):
            per_input += (a[start : start + 256].float() * b[start : start + 256].float()).sum(0)
        grad_scale = torch.zeros_like(log_scale)
        grad_scale.index_add_(0, layer.input_groups, per_input.to(log_scale.dtype))
        return (grad_x if ctx.needs_input_grad[0] else None, grad_scale, None)


class NativeScaleLinear(nn.Module):

    def __init__(self, native, stored_scale, input_groups, out_features):
        super().__init__()
        self.native = native
        self.register_buffer("base_scale", stored_scale.float().clone())
        self.register_buffer("input_groups", input_groups.to(stored_scale.device))
        self.log_scale = nn.Parameter(torch.zeros_like(self.base_scale))
        self.out_features = out_features
        self.bias = native.q_tensors.get("bias")
        if self.bias is not None:
            self.bias = self.bias[:out_features]
        if not torch.isfinite(self.base_scale).all() or not (self.base_scale > 0).all():
            raise ValueError("EXL2 group scales must be finite and positive")

    @torch.no_grad()
    def stored_scale(self, log_scale=None):
        gain = self.log_scale if log_scale is None else log_scale
        return (self.base_scale * gain.exp()).half()

    @torch.no_grad()
    def set_scales(self, log_scale):
        disk = self.stored_scale(log_scale)
        if not torch.isfinite(disk).all() or not (disk > 0).all():
            raise FloatingPointError("Calibration produced invalid FP16 scales")
        # EXL2 divides the stored FP16 scale by 256 when loading a matrix.
        self.native.q_tensors["q_scale_max"].copy_(disk / 256)

    def reconstruct(self):
        return self.native.get_weight_tensor_dq()[:, : self.out_features]

    def forward(self, x):
        return NativeScaleFunction.apply(x, self.log_scale, self)


def build_student(export, dev):
    from transformers import AutoConfig, AutoModelForCausalLM
    from exllamav2 import ExLlamaV2Config
    from exllamav2.linear import ExLlamaV2Linear

    cfg = AutoConfig.from_pretrained(export, local_files_only=True)
    if cfg.model_type != "llama" or cfg.tie_word_embeddings:
        raise ValueError("Alignment requires an untied Llama-family model")
    store = TensorStore(export)
    native_cfg = ExLlamaV2Config(str(export))
    native_cfg.prepare(no_tensors=True)
    if native_cfg.logit_scale != 1 or native_cfg.norm_head:
        raise ValueError("Unsupported EXL2 logit scale or normalized head")
    owner = SimpleNamespace(config=native_cfg)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.float16, attn_implementation="sdpa"
        )
    scaled = {}
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or f"{name}.q_weight" not in store.keys:
            continue
        tensors = {
            suffix: store.get(f"{name}.{suffix}", dev)
            for suffix in ("q_weight", "q_invperm", "q_scale", "q_scale_max", "q_groups")
        }
        if module.bias is not None:
            tensors["bias"] = store.get(f"{name}.bias", dev)
        groups = group_indices(
            tensors["q_groups"], tensors["q_invperm"], tensors["q_weight"].shape[0]
        )
        base_scale = tensors["q_scale_max"].clone()
        if groups.max().item() + 1 != len(base_scale):
            raise ValueError(f"Group/scale count mismatch in {name}")
        tensors["q_perm"] = torch.argsort(tensors["q_invperm"].long()).int()
        native = ExLlamaV2Linear(
            owner, name, module.in_features, module.out_features, module.bias is not None
        )
        native.set_device_idx(dev.index or 0)
        native.load(tensors, device_context=False)
        replacement = NativeScaleLinear(native, base_scale, groups, module.out_features)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, leaf, replacement)
        scaled[name] = replacement
    state = {}
    for name, p in model.named_parameters():
        if p.is_meta:
            if name not in store.keys:
                raise ValueError(f"Missing unquantized parameter: {name}")
            state[name] = store.get(name, dev).half()
    model.load_state_dict(state, strict=False, assign=True)
    for module in model.modules():
        if hasattr(module, "inv_freq") and module.inv_freq.is_meta:
            dim = getattr(module, "dim", cfg.hidden_size // cfg.num_attention_heads)
            base = getattr(module, "base", getattr(cfg, "rope_theta", 10000.0))
            inv = 1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim)
            module.register_buffer("inv_freq", inv, persistent=False)
            if hasattr(module, "original_inv_freq"):
                module.original_inv_freq = inv
    for name, p in model.named_parameters():
        if p.is_meta:
            raise ValueError(f"Unloaded parameter: {name}")
        p.requires_grad_(name.endswith(".log_scale"))
    model = model.to(dev)
    model.config.use_cache = False
    return model, scaled, store


def kd_loss(logits, values, indices):
    """Cross entropy with teacher probabilities renormalized over their top-k support."""
    total = torch.zeros((), dtype=torch.float32, device=logits.device)
    for start in range(0, len(logits), 256):
        v, i = values[start : start + 256].float(), indices[start : start + 256].long()
        lp = logits[start : start + 256].float().log_softmax(-1)
        total = total - (v.softmax(-1) * lp.gather(-1, i)).sum()
    return total / len(logits)


@torch.no_grad()
def evaluate(model, ids, labels, rows, dev):
    model.eval()
    agreed, count, ce = 0, 0, 0.0
    for r in rows:
        logits = model(ids[r : r + 1].to(dev), use_cache=False).logits[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        topi = labels["topi"][r].to(dev)
        agreed += (logits.argmax(-1) == topi[:, 0]).sum().item()
        ce += kd_loss(logits, labels["topv"][r].to(dev), topi).item() * len(logits)
        count += len(logits)
    return {"agree_fp16": agreed / count, "topk_ce": ce / count, "tokens": count}


def export_model(store, destination, scaled):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for path in store.directory.iterdir():
        if path.is_file() and (
            path.name
            in (
                "config.json",
                "generation_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
            )
            or path.name.startswith("tokenizer")
            or path.name.endswith(".index.json")
        ):
            shutil.copy2(path, destination / path.name)
    updates = {
        name + ".q_scale_max": layer.stored_scale().cpu().contiguous()
        for name, layer in scaled.items()
    }
    for path in store.files:
        with safe_open(str(path), framework="pt") as f:
            tensors = {k: updates[k] if k in updates else f.get_tensor(k) for k in f.keys()}
            save_file(tensors, str(destination / path.name), metadata=f.metadata())
    return verify_export(store.directory, destination)


def tune(config, source, output, calibration, teacher, work):
    dev = require_cuda()
    c = config["calibration"]
    if Path(output).exists():
        raise FileExistsError(output)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    ids, data_meta, labels, teacher_meta = load_teacher(config, calibration, teacher)
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    model, scaled, store = build_student(source, dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No native scales to calibrate")
    opt = torch.optim.Adam(params, lr=c["lr"])
    steps = c["epochs"] * len(data_meta["train_rows"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)),
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0)
    base = evaluate(model, ids, labels, data_meta["val_rows"], dev)
    best_metrics, best_step = base, 0
    best = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    history = [{"step": 0, **base}]
    updates, skipped, consecutive = 0, 0, 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    g = torch.Generator().manual_seed(c["seed"])
    step = 0
    for _ in range(c["epochs"]):
        order = torch.randperm(len(data_meta["train_rows"]), generator=g).tolist()
        for index in order:
            row = data_meta["train_rows"][index]
            step += 1
            model.train()
            opt.zero_grad(set_to_none=True)
            logits = model(ids[row : row + 1].to(dev), use_cache=False).logits[0]
            loss = kd_loss(logits, labels["topv"][row].to(dev), labels["topi"][row].to(dev))
            loss = loss + c["reg"] * sum(p.square().mean() for p in params)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            finite = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in params)
            if finite:
                torch.nn.utils.clip_grad_norm_(params, c["clip"])
                scaler.step(opt)
                updates += 1
                consecutive = 0
                with torch.no_grad():
                    for p in params:
                        p.clamp_(-math.log(c["scale_bound"]), math.log(c["scale_bound"]))
                schedule.step()
            else:
                skipped += 1
                consecutive += 1
            scaler.update()
            if consecutive >= 8:
                raise FloatingPointError("Eight consecutive non-finite gradients")
            if step % 10 == 0 or step == steps:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "loss": loss.item(),
                            "updates": updates,
                            "skipped": skipped,
                            "seconds": time.perf_counter() - started,
                        }
                    ),
                    flush=True,
                )
            if step % c["eval_every"] == 0 or step == steps:
                metrics = evaluate(model, ids, labels, data_meta["val_rows"], dev)
                history.append({"step": step, **metrics})
                print(json.dumps(history[-1]), flush=True)
                if (metrics["agree_fp16"], -metrics["topk_ce"]) > (
                    best_metrics["agree_fp16"],
                    -best_metrics["topk_ce"],
                ):
                    best_metrics, best_step = metrics, step
                    best = {
                        n: p.detach().cpu().clone()
                        for n, p in model.named_parameters()
                        if p.requires_grad
                    }
    if updates == 0:
        raise RuntimeError("Alignment completed without a successful optimizer update")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(best[name].to(dev))
    model.eval()
    probe_ids = ids[
        data_meta["val_rows"][0] : data_meta["val_rows"][0] + 1, : min(64, ids.shape[1])
    ]
    with torch.no_grad():
        probe = model(probe_ids.to(dev), use_cache=False).logits.cpu().contiguous()
    save_file(
        {"input_ids": probe_ids.contiguous(), "logits": probe}, str(work / "probe.safetensors")
    )
    report = {
        "source": str(Path(source).resolve()),
        "output": str(Path(output).resolve()),
        "calibration": c,
        "input_ids_sha256": data_meta["input_ids_sha256"],
        "teacher_cache_sha256": teacher_meta["cache_sha256"],
        "trainable_parameters": sum(p.numel() for p in params),
        "best_step": best_step,
        "selection": "held-out FP16-draft top1 agreement, then top-k cross entropy",
        "status": "improved" if best_step else "no_validation_improvement",
        "updates": updates,
        "skipped": skipped,
        "seconds": time.perf_counter() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "baseline": base,
        "best": best_metrics,
        "history": history,
    }
    report["export_check"] = export_model(store, output, scaled)
    report["output_shards"] = TensorStore(output).snapshot()
    write_json(work / "training.json", report)
    for layer in scaled.values():
        layer.native.unload()
    return report


@torch.no_grad()
def native_parity(export, probe_path, destination):
    from exllamav2 import ExLlamaV2, ExLlamaV2Config

    require_cuda()
    probe = load_file(str(probe_path))
    cfg = ExLlamaV2Config(str(export))
    cfg.prepare()
    cfg.max_input_len = max(128, probe["input_ids"].shape[1])
    cfg.max_seq_len = max(128, probe["input_ids"].shape[1])
    model = ExLlamaV2(cfg)
    model.load()
    input_device = model.modules[0].embedding.weight.device
    actual = (
        model.forward(probe["input_ids"].to(input_device), last_id_only=False)[
            ..., : cfg.vocab_size
        ]
        .float()
        .cpu()
    )
    expected = probe["logits"].float()
    relative_rmse = (
        ((actual - expected).square().mean() / expected.square().mean().clamp_min(1e-12))
        .sqrt()
        .item()
    )
    agreement = (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
    valid = bool(torch.isfinite(actual).all()) and relative_rmse <= 0.02 and (agreement >= 0.98)
    report = {
        "valid": valid,
        "relative_rmse": relative_rmse,
        "top1_agreement": agreement,
        "tokens": actual.shape[1],
        "limits": {"relative_rmse": 0.02, "top1_agreement": 0.98},
    }
    write_json(destination, report)
    model.unload()
    if not valid:
        raise ValueError(f"Native EXL2 reload differs from calibration model: {report}")
    return report
