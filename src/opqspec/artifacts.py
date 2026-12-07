"""EXL2 tensor storage and export checks."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def digest_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(tensor):
    t = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(str((str(t.dtype), list(t.shape))).encode())
    h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class TensorStore:
    """Select inference shards, ignoring EXL2 calibration/hidden-state work files."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.files = []
        self.keys = {}
        self.shapes = {}
        self.dtypes = {}
        for path in sorted(self.directory.glob("*.safetensors")):
            with safe_open(str(path), framework="pt") as f:
                keys = list(f.keys())
                if not any(
                    k.endswith(".q_weight")
                    or k.startswith("model.layers.")
                    or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")
                    for k in keys
                ):
                    continue
                self.files.append(path)
                for key in keys:
                    if key in self.keys:
                        raise ValueError(f"Duplicate model tensor {key} in {directory}")
                    self.keys[key] = path
                    self.shapes[key] = list(f.get_slice(key).get_shape())
                    self.dtypes[key] = f.get_slice(key).get_dtype()
        if not self.files:
            raise ValueError(f"No inference safetensors in {directory}")

    def get(self, key, device="cpu"):
        with safe_open(str(self.keys[key]), framework="pt", device=str(device)) as f:
            return f.get_tensor(key)

    def snapshot(self):
        """Size and content hash of each inference shard."""
        return {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in self.files}

    def quantization_stats(self):
        params, weight_bytes, stored_bytes, layers = 0, 0, 0, {}
        dtype_bytes = {"I32": 4, "I16": 2, "F16": 2}
        suffixes = ("q_weight", "q_scale", "q_scale_max", "q_invperm", "q_groups")
        for key in self.keys:
            if not key.endswith(".q_weight"):
                continue
            name = key[:-9]
            for suffix in suffixes:
                if f"{name}.{suffix}" not in self.keys:
                    raise ValueError(f"Incomplete EXL2 layer: {name}.{suffix}")
            n_in = self.shapes[f"{name}.q_invperm"][0]
            n_out = self.shapes[key][1]
            n_params = n_in * n_out
            b = 4 * self.shapes[key][0] * n_out
            params += n_params
            weight_bytes += b
            for suffix in suffixes:
                k = f"{name}.{suffix}"
                count = 1
                for dim in self.shapes[k]:
                    count *= dim
                stored_bytes += count * dtype_bytes[self.dtypes[k]]
            layers[name] = {
                "in": n_in,
                "out_padded": n_out,
                "groups": self.shapes[f"{name}.q_scale_max"][0],
            }
        if not layers:
            raise ValueError(f"Not an EXL2 quantized export: {self.directory}")
        return {
            "parameters_padded": params,
            "weight_bpw": 8 * weight_bytes / params,
            "stored_bpw": 8 * stored_bytes / params,
            "layers": layers,
        }


def group_indices(q_groups, q_invperm, num_qrows):
    """Match EXL2 make_group_map, then undo activation ordering (original -> sorted)."""
    groups = q_groups.detach().cpu().long().reshape(-1, 2)
    inv = q_invperm.detach().cpu().long()
    if (
        len(groups) == 0
        or inv.ndim != 1
        or (not torch.equal(inv.sort().values, torch.arange(inv.numel())))
    ):
        raise ValueError("q_invperm must be a permutation")
    rows = []
    previous = 0
    for i, (bits, start) in enumerate(groups.tolist()):
        end = groups[i + 1, 1].item() if i + 1 < len(groups) else num_qrows
        if bits not in (2, 3, 4, 5, 6, 8) or start != previous or end <= start:
            raise ValueError("Invalid EXL2 bit groups or packed row offsets")
        count = (end - start) * 32 // bits
        rows.extend([i] * count)
        previous = end
    if len(rows) < inv.numel() or len(rows) - inv.numel() >= 32:
        raise ValueError("EXL2 groups do not cover the input channels")
    return torch.tensor(rows, dtype=torch.long)[inv]


def verify_export(source, output):
    """Check shapes, dtypes, frozen codes, and permitted scale updates."""
    original, exported = TensorStore(source), TensorStore(output)
    if original.keys.keys() != exported.keys.keys():
        raise ValueError("Export changed the model tensor key set")
    changed = []
    for key in original.keys:
        if (
            original.shapes[key] != exported.shapes[key]
            or original.dtypes[key] != exported.dtypes[key]
        ):
            raise ValueError(f"Export changed shape/dtype of {key}")
        before, after = original.get(key), exported.get(key)
        permitted = key.endswith(".q_scale_max")
        if not torch.equal(before, after):
            if not permitted:
                raise ValueError(f"Export modified frozen tensor: {key}")
            changed.append(key)
        if permitted and (
            not torch.isfinite(after).all()
            or (key.endswith(".q_scale_max") and (not (after > 0).all()))
        ):
            raise ValueError(f"Invalid calibrated tensor: {key}")
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        a, b = Path(source) / name, Path(output) / name
        if a.exists() and (not b.exists() or sha256_file(a) != sha256_file(b)):
            raise ValueError(f"Export changed or dropped {name}")
    return {"valid": True, "changed_tensors": changed, "stats": exported.quantization_stats()}
