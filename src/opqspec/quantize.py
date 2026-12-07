"""EXL2 conversion with OPQSpec candidate scoring."""

import json
import runpy
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

from .artifacts import TensorStore, write_json
from .data import load_calibration
from .scoring import hybrid_score


def fixed_tokenizer_adapter(ids, metadata, measurement_rows):
    train = ids[metadata["train_rows"]].contiguous()

    def tokenize(job, save_fn, tokenizer, measure=False, noise_rows=None):
        chosen = train[:measurement_rows] if measure else train
        length = job["measurement_length"] if measure else job["length"]
        if chosen.shape[1] != length:
            raise ValueError("Converter length differs from calibration blocks")
        path = Path(job["out_dir"]) / "cal_data.safetensors"
        save_file({"input_ids": chosen}, str(path))
        job["measurement_rows" if measure else "dataset_rows"] = len(chosen)
        job["cal_filename"] = str(path)
        save_fn()

    adapter = types.ModuleType("exllamav2.conversion.tokenize")
    adapter.tokenize = tokenize
    return adapter


def quantize(config):
    if not torch.cuda.is_available():
        raise RuntimeError("EXL2 conversion requires CUDA")
    from exllamav2.conversion import measure, optimize
    from .allocator import optimize as allocate

    root = Path(config["run_dir"])
    work, output = root / "quantization", root / "model"
    if work.exists() or output.exists():
        raise FileExistsError("Use a fresh quantization directory")
    settings = config["quantization"]
    ids, metadata = load_calibration(root / "calibration.safetensors")
    torch.manual_seed(config["calibration"]["seed"])
    adapter = fixed_tokenizer_adapter(ids, metadata, settings["measurement_rows"])
    # The converter imports its tokenizer at module entry.
    sys.modules["exllamav2.conversion.tokenize"] = adapter
    optimize.optimize = allocate

    if settings["method"] == "opqspec":

        def score(module, hidden_states, target_states, cache, attn_params):
            values = []
            for inputs, reference in zip(hidden_states, target_states):
                test = module.forward(inputs.to("cuda:0"), cache, attn_params)
                if not module.model.config.arch.lm.residual_stream_fp32:
                    test = test.clamp(-65504, 65504)
                values.append(hybrid_score(reference.to("cuda:0")[0], test[0], settings))
            return max(1e-6, torch.stack(values).mean().item())

        measure.test_error = score

    sys.argv = [
        "convert_exl2",
        "-i",
        config["fp16_draft"],
        "-o",
        str(work),
        "-cf",
        str(output),
        "-b",
        str(settings["bits"]),
        "-hb",
        str(settings["head_bits"]),
        "-r",
        str(len(metadata["train_rows"])),
        "-mr",
        str(settings["measurement_rows"]),
        "-l",
        str(ids.shape[1]),
        "-ml",
        str(ids.shape[1]),
    ]
    try:
        runpy.run_module("exllamav2.conversion.convert_exl2", run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    store = TensorStore(output)
    report = {
        "settings": settings,
        "calibration_sha256": metadata["input_ids_sha256"],
        "train_rows": metadata["train_rows"],
        "measurement_rows": metadata["train_rows"][: settings["measurement_rows"]],
        "hessian": "ordinary in measurement and reconstruction",
        "storage": store.quantization_stats(),
        "shards": store.snapshot(),
    }
    write_json(root / "quantization.json", report)
    print(json.dumps(report["storage"], indent=2))
