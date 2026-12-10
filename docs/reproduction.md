# Reproduction guide

## Default configuration

The supplied configurations use a Llama-2-7B-chat draft and an FP16 Llama-2-13B-chat target.

| Setting | Value |
|---|---|
| Draft body budget / output head | 3 bpw / 6-bit option |
| Score weights: outlier / KL / cosine | 0.6 / 0.1 / 0.3 |
| Feature temperature / saliency exponent | 10 / 1.5 |
| Calibration | WikiText-2, 128 train + 16 validation blocks |
| Block length / measurement blocks | 2,048 / 16 |
| Target precision | FP16 |
| GPU layout | 1 draft + 2 target, 20 target layers each |
| Processes | 2: one draft process, one target process |
| Draft window / initial PV setting | 19 / 3 |
| Workload | MT-Bench first turns, batch 1, greedy |
| Output length | 256 tokens per question, fixed length |

The 70B results on the repository homepage are the paper's three-task comparison. The example commands below run the 13B MT-Bench configuration.

## Models and data

Place local Hugging Face model directories, including the tokenizer files, at `models/llama-2-7b-chat` and `models/llama-2-13b-chat`. Set `fp16_draft` in both `configs/v1.json` and `configs/v2.json` if your draft is stored elsewhere, and set `target` in `configs/benchmark.json`. Each path is resolved relative to its configuration file.

The benchmark loads an unquantized Llama-family target (`model_type: "llama"`) and an EXL2 draft with the same vocabulary and special tokens. `target_layers` must account for every target decoder layer.

Export the [WikiText-2 training split](https://huggingface.co/datasets/Salesforce/wikitext) as plain text:

```sh
mkdir -p data
python - <<'PY'
from pathlib import Path
from datasets import load_dataset

data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
text = "\n\n".join(row["text"] for row in data if row["text"].strip())
Path("data/wikitext-2-train.txt").write_text(text, encoding="utf-8")
PY
```

Download the official [MT-Bench questions](https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/data/mt_bench/question.jsonl):

```sh
curl -fL https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl \
  -o data/mt_bench.jsonl
```

Draft preparation samples distinct, non-overlapping calibration blocks. In the configurations, `rows: 144` is the total: 128 training blocks plus 16 held-out validation blocks. The same prepared split is reused by v2.

Other calibration inputs are supported:

| Configuration field | Input |
|---|---|
| `calibration.text_source` | Plain text, or an Arrow/Parquet table with a `text` column |
| `calibration.input_ids` | Safetensors with an integer `input_ids` tensor, at least 144 rows × 2,048 tokens for the defaults |
| `calibration.file` | Previously prepared `calibration.safetensors`, accompanied by its `calibration.json` metadata |

Set one calibration input field per configuration.

## Draft preparation

Run the commands in the [README](../README.md#3-prepare-a-draft). The workflows and outputs are:

| Workflow | Stages | Draft path |
|---|---|---|
| v1 | `prepare → quantize` | `outputs/v1/model` |
| v2, reusing v1 | `prepare → teacher → align → verify` | `outputs/v2/aligned_model` |

`opqspec run --config CONFIG --stage STAGE` runs a selected stage after its prerequisites are complete. `teacher`, `align`, and `verify` belong to v2. Use a new `run_dir` when changing preparation settings. Repeating an unchanged run reuses completed stages after checking their outputs.

The run directory contains the resolved `config.json`, calibration blocks and metadata, stage logs, quantization measurements, and exported model. v2 also records its teacher cache, training reports, and native export checks.

## Downloaded drafts

The [pretrained drafts](../README.md#pretrained-drafts) can be benchmarked directly. After downloading a checkpoint and providing the FP16 target and MT-Bench questions, create a benchmark configuration:

```sh
python - <<'PYCONFIG'
import json
from pathlib import Path

config = json.loads(Path("configs/benchmark.json").read_text())
config.update(
    draft="../models/Llama-2-7b-chat-OPQSpec-PQD-3bpw",
    output_dir="../outputs/benchmark-pretrained-opqspec",
    window_profile=None,
    PV=3,
)
Path("configs/benchmark-pretrained.json").write_text(json.dumps(config, indent=2) + "\n")
PYCONFIG

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec benchmark --config configs/benchmark-pretrained.json
```

This uses the default FP16-13B target and fixed PV=3. For the EXL2 control, use its downloaded directory and a separate `output_dir`, keeping the remaining settings fixed. Window profiling additionally uses the prepared calibration blocks described below.

Model cards report a separate 70B-target MT-Bench evaluation and provide `evaluation.json` with the underlying aggregate counts and timing protocol. Their `quantization_info.json` records actual storage and weight checksums.

## Window profiling

Profiling uses held-out WikiText-2 calibration rows. The default selects eight rows and sets

```text
PV = min(gamma - 1, max(1, floor(mean accepted draft length)))
```

`opqspec profile` writes `window.json` into `output_dir`. Set `window_profile` to that file before running the benchmark. For the default configuration, the value is `../outputs/benchmark-v1/window.json`.

To profile v2, create a configuration for the aligned draft:

```sh
python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("configs/benchmark.json").read_text())
config.update(
    draft="../outputs/v2/aligned_model",
    output_dir="../outputs/benchmark-v2",
    window_profile=None,
)
Path("configs/benchmark-v2.json").write_text(json.dumps(config, indent=2) + "\n")
PY

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec profile --config configs/benchmark-v2.json
```

Set `window_profile` in the new configuration to `../outputs/benchmark-v2/window.json`, then run:

```sh
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec benchmark --config configs/benchmark-v2.json
```

Window files are tied to the draft path, target path, and `gamma`. Use a fresh output directory when profiling a new configuration; existing `window.json` files are preserved.

## Controlled comparisons

| Comparison | Configuration change | Shared settings |
|---|---|---|
| EXL2 vs. OPQSpec | In a copy of `configs/v1.json`, set `quantization.method` to `exl2` and choose a new `run_dir` | Candidate pool, allocation search, calibration tokens, and bit budget |
| v1 vs. v2 | Change `draft` to the corresponding exported model | Target, questions, output budget, PV, and GPU allocation |
| PEARL vs. pre-verification | Set benchmark `method` to `pearl` or `pv` | Draft checkpoint, target, workload, and GPU allocation |
| AR baseline | Set benchmark `method` to `ar` | Target checkpoint, placement, and workload |

For a fixed-window quantization comparison, set `window_profile` to `null` and use the same `PV` value for all drafts. With `method: "pearl"`, the decoder uses PV=1. Give each benchmark configuration its own `output_dir`.

The launcher always uses two processes and exposes one draft GPU plus one GPU per `target_layers` entry. Keep `CUDA_VISIBLE_DEVICES=0,1,2` for the default AR run as well; its draft GPU is idle and the report counts two active GPUs. The per-GPU throughput ratio is `(SD throughput / 3) / (AR throughput / 2)`.

Run timing repetitions in fresh processes and rotate method order. Reports save the actual configuration, output token IDs, and acceptance counts alongside wall time.

## Timing and result files

Each benchmark invocation creates a new `run_000.json`, `run_001.json`, and so on. Generation uses a fixed output budget with EOS stopping disabled.

- `summary.tokens_per_second`: total emitted tokens divided by total elapsed time. Timing includes prefill, drafting, verification, communication, synchronization, and executed rollback work. Model loading, tokenization, and warmup precede timing.
- `summary.MAT`: accepted draft tokens per completed logical verification cycle, excluding corrective and bonus target tokens. AR reports `null` for MAT.
- `summary.target_calls`: target forward calls in measured generation.
- `questions`: per-question token IDs, elapsed time, output length, acceptance counts, and target calls.
- `settings`, `active_gpus`, and `target_dtype`: the resolved configuration, active GPU count, and target precision.

The parallel decoder combines the initial pre-verification prefix and its first post-verification suffix into one logical cycle. Subsequent full draft blocks each form a cycle. See [method details](method.md) for the scoring, scale calibration, and verification rules.
