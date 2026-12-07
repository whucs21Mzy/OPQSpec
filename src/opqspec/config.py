"""Configuration loading and versioned workflows."""

import json
import math
from pathlib import Path


def stages(config):
    result = ["prepare"]
    if not config.get("source_quantized"):
        result.append("quantize")
    if config["version"] == "v2":
        result.extend(("teacher", "align", "verify"))
    return result


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for key in ("run_dir", "fp16_draft", "source_quantized"):
        if config.get(key):
            config[key] = str((path.parent / Path(config[key]).expanduser()).resolve())
    for key in ("text_source", "input_ids", "file"):
        if config["calibration"].get(key):
            config["calibration"][key] = str(
                (path.parent / Path(config["calibration"][key]).expanduser()).resolve()
            )
    validate(config)
    return config


def validate(config):
    if config.get("version") not in ("v1", "v2"):
        raise ValueError("version must be v1 or v2")
    for key in ("run_dir", "fp16_draft"):
        if not config.get(key):
            raise ValueError(f"Missing {key}")
    c = config["calibration"]
    if sum(bool(c.get(k)) for k in ("text_source", "input_ids", "file")) != 1:
        raise ValueError("Set one of calibration.text_source, input_ids, or file")
    if not 0 < c["val_rows"] < c["rows"] or c["length"] < 2:
        raise ValueError("Need rows > val_rows > 0 and length >= 2")
    if not config.get("source_quantized"):
        q = config["quantization"]
        if q["method"] not in ("opqspec", "exl2"):
            raise ValueError("quantization.method must be opqspec or exl2")
        if not 2 <= q["bits"] <= 8 or q["head_bits"] not in (2, 3, 4, 5, 6, 8):
            raise ValueError("Invalid bit budget")
        if not 0 < q["measurement_rows"] <= c["rows"] - c["val_rows"]:
            raise ValueError("Measurement rows must fit the training split")
        weights = q["opq_weights"]
        if (
            len(weights) != 3
            or any(not math.isfinite(w) or w < 0 for w in weights)
            or not math.isclose(sum(weights), 1.0)
        ):
            raise ValueError("Score weights must be nonnegative and sum to one")
        if (
            not math.isfinite(q["opq_alpha"])
            or q["opq_alpha"] < 0
            or not math.isfinite(q["opq_temperature"])
            or q["opq_temperature"] <= 0
        ):
            raise ValueError("Invalid saliency exponent or feature temperature")
    if config["version"] == "v2":
        if c["epochs"] < 1 or c["topk"] < 1 or c["eval_every"] < 1:
            raise ValueError("Invalid alignment schedule")
        if c["lr"] <= 0 or c["scale_bound"] <= 1 or c["clip"] <= 0 or c["reg"] < 0:
            raise ValueError("Invalid alignment optimizer settings")
    root = Path(config["run_dir"])
    for source in (config["fp16_draft"], config.get("source_quantized")):
        if source and (
            root == Path(source) or root in Path(source).parents or Path(source) in root.parents
        ):
            raise ValueError("Run directory and model directories must be separate")
