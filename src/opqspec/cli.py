"""Command-line entry points."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .config import load_config, stages


def artifact_paths(root, stage):
    return {
        "prepare": [root / "calibration.json", root / "calibration.safetensors"],
        "quantize": [root / "quantization.json", *sorted((root / "model").glob("*"))],
        "teacher": [root / "teacher.json", root / "teacher.safetensors"],
        "align": [
            root / "alignment/training.json",
            root / "alignment/probe.safetensors",
            *sorted((root / "aligned_model").glob("*")),
        ],
        "verify": [root / "alignment/export_check.json", root / "alignment/native_parity.json"],
    }[stage]


def fingerprints(paths):
    from .artifacts import sha256_file

    result = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        result[str(path)] = sha256_file(path)
    return result


def worker(config, stage):
    from .artifacts import TensorStore, read_json, verify_export, write_json
    from .data import load_calibration, prepare_data, tokenizer_fingerprint

    root = Path(config["run_dir"])
    data, teacher = root / "calibration.safetensors", root / "teacher.safetensors"
    source = config.get("source_quantized") or str(root / "model")
    output, work = root / "aligned_model", root / "alignment"
    if stage == "prepare":
        reused = config["calibration"].get("file")
        if reused:
            if data.exists():
                raise FileExistsError(data)
            ids, meta = load_calibration(reused)
            c = config["calibration"]
            if (
                list(ids.shape) != [c["rows"], c["length"]]
                or len(meta["val_rows"]) != c["val_rows"]
            ):
                raise ValueError("Reused calibration shape/split differs from config")
            if meta["tokenizer_sha256"] != tokenizer_fingerprint(config["fp16_draft"]):
                raise ValueError("Reused calibration tokenizer differs from FP draft")
            shutil.copyfile(reused, data)
            shutil.copyfile(Path(reused).with_suffix(".json"), data.with_suffix(".json"))
        else:
            prepare_data(config, data)
    elif stage == "quantize":
        from .quantize import quantize

        quantize(config)
    else:
        from .alignment import native_parity, teacher_cache, tune

        if stage == "teacher":
            teacher_cache(config, data, teacher)
        elif stage == "align":
            tune(config, source, output, data, teacher, work)
        elif stage == "verify":
            trained = read_json(work / "training.json")
            if trained["output_shards"] != TensorStore(output).snapshot():
                raise ValueError("Aligned weights changed after export")
            write_json(
                work / "export_check.json",
                verify_export(source, output),
            )
            native_parity(output, work / "probe.safetensors", work / "native_parity.json")


def run(config_path, selected):
    config = load_config(config_path)
    sequence = stages(config)
    if selected != "all" and selected not in sequence:
        raise ValueError(f"{selected} is not part of {config['version']}: {', '.join(sequence)}")
    root = Path(config["run_dir"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "config.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Run configuration changed; use a new run_dir")
        else:
            manifest.write_text(json.dumps(config, indent=2) + "\n")
        required = sequence if selected == "all" else sequence[: sequence.index(selected) + 1]
        for stage in required:
            done = root / f"{stage}.done.json"
            if done.exists():
                old = json.loads(done.read_text())
                if fingerprints(artifact_paths(root, stage)) != old:
                    raise ValueError(f"{stage} artifacts changed")
                print(f"{stage}: complete", flush=True)
                continue
            if selected != "all" and stage != selected:
                raise ValueError(f"Run {stage} before {selected}")
            log = root / f"{stage}.log"
            print(f"{stage}: {log}", flush=True)
            with log.open("a") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "opqspec",
                        "_stage",
                        "--config",
                        str(manifest),
                        "--stage",
                        stage,
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            done.write_text(json.dumps(fingerprints(artifact_paths(root, stage)), indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opqspec")
    sub = parser.add_subparsers(
        dest="command", required=True, metavar="{plan,run,inspect,benchmark,profile}"
    )
    for name, description in (
        ("plan", "Show draft preparation stages"),
        ("run", "Prepare a quantized draft"),
        ("_stage", None),
    ):
        item = sub.add_parser(name, **({"help": description} if description else {}))
        item.add_argument("--config", required=True)
        if name != "plan":
            item.add_argument(
                "--stage",
                default="all",
                choices=("all", "prepare", "quantize", "teacher", "align", "verify"),
            )
    item = sub.add_parser("inspect", help="Inspect EXL2 storage")
    item.add_argument("model")
    for name, description in (
        ("benchmark", "Evaluate MT-Bench first turns"),
        ("profile", "Profile the verification window"),
    ):
        item = sub.add_parser(name, help=description)
        item.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        config = load_config(args.config)
        print(
            json.dumps(
                {
                    "version": config["version"],
                    "stages": stages(config),
                    "run_dir": config["run_dir"],
                },
                indent=2,
            )
        )
    elif args.command == "run":
        run(args.config, args.stage)
    elif args.command == "_stage":
        config = load_config(args.config)
        if args.stage not in stages(config):
            parser.error("Invalid stage for this version")
        worker(config, args.stage)
    elif args.command == "inspect":
        from .artifacts import TensorStore

        print(json.dumps(TensorStore(args.model).quantization_stats(), indent=2))
    else:
        from .inference.benchmark import run_benchmark

        run_benchmark(args.config, profile=args.command == "profile")
