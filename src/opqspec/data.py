"""Calibration blocks and tokenizer fingerprints."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .artifacts import digest_json, read_json, sha256_file, tensor_digest, write_json


def tokenizer_fingerprint(directory):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    return digest_json(
        {
            "vocab": tok.get_vocab(),
            "special_tokens": tok.special_tokens_map,
            "bos": tok.bos_token_id,
            "eos": tok.eos_token_id,
            "pad": tok.pad_token_id,
        }
    )


def prepare_data(config, destination):
    """Sample distinct, non-overlapping blocks and reserve a validation split."""
    from transformers import AutoTokenizer

    c = config["calibration"]
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    fp = tokenizer_fingerprint(config["fp16_draft"])
    if c.get("input_ids"):
        supplied = load_file(c["input_ids"])["input_ids"]
        if supplied.dtype not in (torch.int32, torch.int64):
            raise ValueError("Supplied input_ids must contain integer token IDs")
        if supplied.ndim != 2 or supplied.shape[0] < c["rows"] or supplied.shape[1] != c["length"]:
            raise ValueError(
                "Supplied input_ids must have at least rows rows and exactly length tokens"
            )
        unique = {tuple(row): row for row in supplied.long().tolist()}
        pool = torch.tensor(list(unique.values()), dtype=torch.long)
        source = c["input_ids"]
    else:
        source = c["text_source"]
        path = Path(source)
        if path.suffix in (".arrow", ".parquet"):
            from datasets import Dataset

            dataset = (
                Dataset.from_file(str(path))
                if path.suffix == ".arrow"
                else Dataset.from_parquet(str(path))
            )
            if "text" not in dataset.column_names:
                raise ValueError("Calibration table must have a text column")
            text = "\n\n".join((x for x in dataset["text"] if x and x.strip()))
        else:
            text = path.read_text()
        tok = AutoTokenizer.from_pretrained(config["fp16_draft"], local_files_only=True)
        tokens = tok(text, add_special_tokens=False, verbose=False)["input_ids"]
        count = len(tokens) // c["length"]
        pool = torch.tensor(tokens[: count * c["length"]], dtype=torch.long).view(
            count, c["length"]
        )
        unique = {tuple(row): row for row in pool.tolist()}
        pool = torch.tensor(list(unique.values()), dtype=torch.long)
    if len(pool) < c["rows"]:
        raise ValueError(f"Need {c['rows']} distinct blocks, found {len(pool)}")
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(c["seed"]))
    ids = pool[order[: c["rows"]]].contiguous()
    vocab = read_json(Path(config["fp16_draft"]) / "config.json")["vocab_size"]
    if ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("Calibration token IDs are outside the teacher vocabulary")
    split = c["rows"] - c["val_rows"]
    meta = {
        "input_ids_sha256": tensor_digest(ids),
        "source": str(Path(source).resolve()),
        "source_sha256": sha256_file(source),
        "tokenizer_sha256": fp,
        "train_rows": list(range(split)),
        "val_rows": list(range(split, c["rows"])),
        "shape": list(ids.shape),
        "seed": c["seed"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": ids}, str(destination), metadata={"protocol": json.dumps(meta)})
    write_json(destination.with_suffix(".json"), meta)
    return meta


def load_calibration(path):
    ids = load_file(str(path))["input_ids"]
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Calibration IDs must be integer tensors")
    ids = ids.long()
    meta = read_json(Path(path).with_suffix(".json"))
    if tensor_digest(ids) != meta["input_ids_sha256"]:
        raise ValueError("Calibration IDs no longer match their recorded fingerprint")
    rows = meta["train_rows"] + meta["val_rows"]
    if (
        ids.ndim != 2
        or not meta["train_rows"]
        or not meta["val_rows"]
        or sorted(rows) != list(range(len(ids)))
    ):
        raise ValueError("Calibration splits must partition the rows without overlap")
    return (ids, meta)
