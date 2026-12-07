"""MT-Bench first-turn timing and WikiText window profiling."""

import functools
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from accelerate import Accelerator

from ..artifacts import read_json, sha256_file, write_json
from ..metrics import accepted_prefix, summarize, window_from_counts
from .cache import KVCacheModel
from .draft import NativeDraft
from .pipeline import Pipeline


def load_settings(path):
    path = Path(path).resolve()
    settings = read_json(path)
    for key in ("draft", "target", "questions", "calibration", "window_profile", "output_dir"):
        if settings.get(key):
            settings[key] = str((path.parent / Path(settings[key]).expanduser()).resolve())
    if settings["gamma"] < 2 or settings["max_new_tokens"] < 1 or settings["warmup_tokens"] < 1:
        raise ValueError("Invalid generation lengths")
    if settings["method"] not in ("pv", "pearl", "ar"):
        raise ValueError("method must be pv, pearl, or ar")
    if settings.get("window_profile"):
        profile = read_json(settings["window_profile"])
        if (
            profile["gamma"] != settings["gamma"]
            or profile["draft"] != settings["draft"]
            or profile["target"] != settings["target"]
        ):
            raise ValueError("Window profile belongs to another model pair or gamma")
        settings["PV"] = profile["PV"]
    if not 1 <= settings["PV"] < settings["gamma"]:
        raise ValueError("PV must be in [1, gamma-1]")
    return settings


def layer_map(num_layers, counts):
    if not counts or any(type(n) is not int or n <= 0 for n in counts) or sum(counts) != num_layers:
        raise ValueError("target_layers must assign every decoder layer")
    placement = {"model.embed_tokens": 1, "model.norm": len(counts), "lm_head": len(counts)}
    layer = 0
    for device, count in enumerate(counts, 1):
        for index in range(layer, layer + count):
            placement[f"model.layers.{index}"] = device
        layer += count
    return placement


def load_models(settings, accelerator, need_draft=True):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if accelerator.num_processes != 2:
        raise ValueError("Launch two processes with torchrun --nproc_per_node=2")
    if torch.cuda.device_count() != len(settings["target_layers"]) + 1:
        raise ValueError("Expose one draft GPU plus one GPU per target_layers entry")
    target_config = AutoConfig.from_pretrained(settings["target"], local_files_only=True)
    if target_config.model_type != "llama" or getattr(target_config, "quantization_config", None):
        raise ValueError("This benchmark uses an unquantized Llama-family target")
    tokenizer = AutoTokenizer.from_pretrained(
        settings["target"], local_files_only=True, use_fast=False
    )
    args = SimpleNamespace(
        gamma=settings["gamma"],
        pre_verify_steps=settings["PV"],
        max_tokens=settings["max_new_tokens"],
    )
    runner = Pipeline(args, accelerator)
    runner.vocab_size = target_config.vocab_size
    rank = accelerator.process_index
    if rank == 0 and need_draft:
        from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache

        draft_tokenizer = AutoTokenizer.from_pretrained(
            settings["draft"], local_files_only=True, use_fast=False
        )
        if (
            draft_tokenizer.get_vocab() != tokenizer.get_vocab()
            or draft_tokenizer.special_tokens_map != tokenizer.special_tokens_map
        ):
            raise ValueError("Draft and target tokenizers differ")
        config = ExLlamaV2Config(settings["draft"])
        config.prepare()
        config.max_seq_len = settings["max_seq_len"]
        runner.draft_model = ExLlamaV2(config)
        runner.draft_model.set_device_map = functools.partial(
            runner.draft_model.set_device_map, embed_cpu=False
        )
        runner.draft_model.load(
            [settings["draft_memory_gib"]] + [0] * len(settings["target_layers"])
        )
        if {module.device_idx for module in runner.draft_model.modules} != {0}:
            raise ValueError("Draft must reside on logical GPU 0")
        runner.draft_cache = ExLlamaV2Cache(
            runner.draft_model, max_seq_len=settings["max_seq_len"], lazy=False
        )
    accelerator.wait_for_everyone()
    if rank == 1:
        mapping = layer_map(target_config.num_hidden_layers, settings["target_layers"])
        runner.target_model = AutoModelForCausalLM.from_pretrained(
            settings["target"],
            config=target_config,
            device_map=mapping,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            local_files_only=True,
            attn_implementation="sdpa",
        ).eval()
        if any(
            p.device.type != "cuda" or p.dtype != torch.float16
            for p in runner.target_model.parameters()
        ):
            raise ValueError("Target must be fully resident in FP16")
        runner.target_in_dev = runner.target_model.model.embed_tokens.weight.device
        runner.actual_target_calls = 0

        def count_calls(module, inputs, output):
            runner.actual_target_calls += 1

        runner.target_model.register_forward_hook(count_calls)
    accelerator.wait_for_everyone()
    return runner, tokenizer


def synchronize(accelerator, target_devices):
    devices = [0] if accelerator.process_index == 0 else list(range(1, target_devices + 1))
    for device in devices:
        torch.cuda.synchronize(device)


@torch.inference_mode()
def autoregressive(runner, ids, count):
    current, cache = ids.to(runner.target_in_dev), None
    generated = []
    for _ in range(count):
        output = runner.target_model(current, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        token = output.logits[:, -1, : runner.vocab_size].argmax(-1, keepdim=True)
        generated.append(token)
        current = token.to(runner.target_in_dev)
    return torch.cat([ids.to(generated[0].device), *generated], dim=1)


@torch.inference_mode()
def generate(runner, ids, settings, method, count):
    rank, accelerator = runner.accelerator.process_index, runner.accelerator
    runner.args.max_tokens = count
    runner.args.pre_verify_steps = 1 if method == "pearl" else settings["PV"]
    if rank == 0 and method != "ar":
        runner.draft_cache.current_seq_len = 0
    accepted_start = len(runner.accepted_per_cycle)
    if rank == 1:
        runner.actual_target_calls = 0
    accelerator.wait_for_everyone()
    synchronize(accelerator, len(settings["target_layers"]))
    started = time.perf_counter()
    if method == "ar":
        if rank == 1:
            result = autoregressive(runner, ids, count)
        else:
            result = None
    else:
        result = runner.generate(ids)
    synchronize(accelerator, len(settings["target_layers"]))
    elapsed = torch.tensor(
        time.perf_counter() - started, device=accelerator.device, dtype=torch.float64
    )
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    payload = [None]
    if rank == 1:
        payload[0] = {
            "ids": result[0, ids.shape[1] : ids.shape[1] + count].cpu().tolist(),
            "target_calls": runner.actual_target_calls,
        }
    dist.broadcast_object_list(payload, src=1)
    return {
        "seconds": elapsed.item(),
        "output_tokens": len(payload[0]["ids"]),
        "output_ids": payload[0]["ids"],
        "target_calls": payload[0]["target_calls"],
        "accepted_tokens": sum(runner.accepted_per_cycle[accepted_start:]),
        "cycles": len(runner.accepted_per_cycle) - accepted_start,
    }


@torch.inference_mode()
def profile_window(runner, settings):
    from ..data import load_calibration

    ids, metadata = load_calibration(settings["calibration"])
    selected = metadata["val_rows"][: settings["profile_rows"]]
    if not selected:
        raise ValueError("Window profiling needs held-out calibration rows")
    rank, device = runner.accelerator.process_index, runner.accelerator.device
    counts = []
    for row in selected:
        prefix = ids[row : row + 1, : settings["profile_prompt_tokens"]].to(device)
        if rank == 0:
            runner.draft_cache.current_seq_len = 0
            model = NativeDraft(runner.draft_model, runner.draft_cache)
        else:
            model = KVCacheModel(runner.target_model, runner.vocab_size)
        for _ in range(settings["profile_cycles"]):
            if prefix.shape[1] + settings["gamma"] + 1 > settings["max_seq_len"]:
                raise ValueError("Profiling exceeds max_seq_len")
            proposed = torch.zeros((1, settings["gamma"]), dtype=torch.long, device=device)
            if rank == 0:
                model.ingest(prefix)
                proposed.copy_(model.generate(prefix, settings["gamma"])[:, -settings["gamma"] :])
            dist.broadcast(proposed, src=0)
            predictions = torch.zeros(settings["gamma"] + 1, dtype=torch.long, device=device)
            if rank == 1:
                result = model.matrix_verify(
                    torch.cat((prefix, proposed), dim=1), settings["gamma"]
                )
                predictions.copy_(result[0, -settings["gamma"] - 1 :].to(device))
            dist.broadcast(predictions, src=1)
            accepted, emitted = accepted_prefix(proposed[0].tolist(), predictions.tolist())
            counts.append(accepted)
            prefix = torch.cat((prefix, torch.tensor([emitted], device=device)), dim=1)
            if rank == 1:
                model.rollback(prefix.shape[1] - 1)
    return {
        **window_from_counts(counts, settings["gamma"]),
        "accepted_per_cycle": counts,
        "gamma": settings["gamma"],
        "draft": settings["draft"],
        "target": settings["target"],
        "calibration_sha256": metadata["input_ids_sha256"],
        "rows": selected,
        "rule": "min(gamma-1, max(1, floor(mean accepted draft length)))",
    }


def run_benchmark(config_path, profile=False):
    settings = load_settings(config_path)
    accelerator = Accelerator()
    torch.manual_seed(settings["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        runner, tokenizer = load_models(
            settings, accelerator, need_draft=profile or settings["method"] != "ar"
        )
        output = Path(settings["output_dir"])
        if profile:
            result = profile_window(runner, settings)
            if accelerator.is_main_process:
                output.mkdir(parents=True, exist_ok=True)
                destination = output / "window.json"
                if destination.exists():
                    raise FileExistsError(destination)
                write_json(destination, result)
                print(json.dumps(result, indent=2))
            return
        from fastchat.model import get_conversation_template

        questions = [
            json.loads(line)
            for line in Path(settings["questions"]).read_text().splitlines()
            if line.strip()
        ]
        if settings.get("question_limit", 0):
            questions = questions[: settings["question_limit"]]
        if not questions or len({q["question_id"] for q in questions}) != len(questions):
            raise ValueError("Questions are empty or contain duplicate IDs")
        prepared = []
        for question in questions:
            conv = get_conversation_template(settings["conversation_template"])
            conv.append_message(conv.roles[0], question["turns"][0])
            conv.append_message(conv.roles[1], None)
            ids = tokenizer(conv.get_prompt(), return_tensors="pt").input_ids
            if (
                ids.shape[1] + settings["max_new_tokens"] + 2 * settings["gamma"]
                > settings["max_seq_len"]
            ):
                raise ValueError(f"Question {question['question_id']} exceeds max_seq_len")
            prepared.append((question, ids))
        generate(runner, prepared[0][1], settings, settings["method"], settings["warmup_tokens"])
        rows = []
        for question, ids in prepared:
            row = generate(runner, ids, settings, settings["method"], settings["max_new_tokens"])
            row.update(question_id=question["question_id"], input_tokens=ids.shape[1])
            rows.append(row)
        if accelerator.is_main_process:
            report = {
                "settings": settings,
                "summary": summarize(rows),
                "questions": rows,
                "questions_sha256": sha256_file(settings["questions"]),
                "target_dtype": "float16",
                "batch_size": 1,
                "sampling": "greedy",
                "stop_on_eos": False,
                "timing_includes_prefill": True,
                "active_gpus": len(settings["target_layers"]) + (settings["method"] != "ar"),
                "torch": torch.__version__,
            }
            output.mkdir(parents=True, exist_ok=True)
            index = 0
            while (output / f"run_{index:03d}.json").exists():
                index += 1
            destination = output / f"run_{index:03d}.json"
            with destination.open("x") as stream:
                json.dump(report, stream, indent=2)
                stream.write("\n")
            print(json.dumps(report["summary"], indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
