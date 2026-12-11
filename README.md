<div align="center">

# OPQSpec

### Outlier-Preserved Quantization for Speculative Decoding

**AAAI 2027 · Main Track**

Ziyang Ma · Zihong Zhang · Zuchao Li · Baoyuan Qi

[arXiv](https://arxiv.org/abs/2612.16478) · [PDF](https://arxiv.org/pdf/2612.16478) · [Models](#pretrained-drafts) · [Results](#results) · [Quick start](#quick-start) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

</div>

OPQSpec is a post-training quantization (PTQ) framework for large language model (LLM) drafts in speculative decoding. It balances **token acceptance** with **draft execution cost** through mixed-precision quantization and parallel pre-verification.

- **Acceptance-oriented quantization.** Activation-weighted reconstruction, cosine similarity, and feature KL guide precision allocation across attention and MLP sublayers.
- **Parallel pre-verification.** A window profiled on calibration data lets the target begin verification while the draft generates the remaining proposals.
- **Post-quantization scale calibration.** Optional FP-draft distillation updates stored group scales and folds the learned factors into the EXL2 weights.

![OPQSpec framework: mixed-precision draft quantization and parallel pre-verification](docs/assets/overview.png)

## Results

OPQSpec achieves up to **6.06× end-to-end speedup** over autoregressive target decoding across Llama-2, CodeLlama, and Vicuna model pairs.

The main paper's 3bpw Llama-2-7B → FP16-70B comparison shows the gains from draft quantization and pre-verification:

| Draft | Verification | Mean accepted tokens ↑ | Speedup over AR ↑ |
|---|---|---:|---:|
| EXL2 | PEARL | 5.76 | 3.10× |
| OPQSpec | PEARL | **6.48** | 3.45× |
| OPQSpec | Pre-verification, M=4 | 6.47 | **3.76×** |

These are three-task means over MT-Bench, GSM8K, and HumanEval. The two OPQSpec rows share draft weights; the target remains FP16.

## Pretrained drafts

Download the evaluated Llama-2-7B-chat checkpoints in native EXL2 format:

| Draft | Body budget / head | MAT with PEARL | Download |
|---|---|---:|---|
| EXL2 (MSE control) | 3 bpw / 6-bit option | 4.784 | [Hugging Face](https://huggingface.co/zyMaViewer/Llama-2-7b-chat-EXL2-3bpw) |
| **OPQSpec+PQD** | 3 bpw / 6-bit option | **5.105** | [Hugging Face](https://huggingface.co/zyMaViewer/Llama-2-7b-chat-OPQSpec-PQD-3bpw) |

This checkpoint comparison uses an FP16 Llama-2-70B-chat target, 80 MT-Bench first turns, a 19-token proposal window, and a 1,024-token output cap. OPQSpec+PQD improves MAT by **6.7%** under the same PEARL schedule. Each download includes the tokenizer, configuration, model card, and evaluation summary.

```sh
hf download zyMaViewer/Llama-2-7b-chat-EXL2-3bpw \
  --local-dir models/Llama-2-7b-chat-EXL2-3bpw
hf download zyMaViewer/Llama-2-7b-chat-OPQSpec-PQD-3bpw \
  --local-dir models/Llama-2-7b-chat-OPQSpec-PQD-3bpw
```

To benchmark a downloaded draft directly, follow the [pretrained-checkpoint recipe](docs/reproduction.md#downloaded-drafts). The checkpoints are distributed under the Llama 2 Community License.

## Quick start

The supplied configurations run an **EXL2 Llama-2-7B-chat draft with an FP16 Llama-2-13B-chat target**. Choose the draft preparation workflow below:

| Configuration | Preparation | Exported draft |
|---|---|---|
| [v1](configs/v1.json) | Mixed-precision OPQSpec quantization | `outputs/v1/model` |
| [v2](configs/v2.json) | Reuse v1, then apply scale calibration (PQD) | `outputs/v2/aligned_model` |

### 1. Install

Use Linux, Python 3.10, an NVIDIA GPU, and a CUDA/C++ toolchain compatible with PyTorch. Draft preparation uses one GPU; v2 also loads the FP16 draft teacher on that GPU. The default decoding benchmark uses three GPUs.

```sh
git clone https://github.com/whucs21Mzy/OPQSpec.git
cd OPQSpec
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install ninja
python -m pip install -e '.[data,bench]'
python -m pip install --no-build-isolation 'exllamav2 @ git+https://github.com/turboderp-org/exllamav2.git@da07facd10b5c7f35b03664c41a3090c9f093de5'
```

ExLlamaV2 provides quantization kernels and packed-weight inference. OPQSpec provides candidate scoring, allocation, scale calibration, and the verification pipeline.

### 2. Prepare models and data

Place the Hugging Face model directories, including their tokenizers, and the data at the paths below, or edit the corresponding JSON configurations:

```text
models/
  llama-2-7b-chat/
  llama-2-13b-chat/
data/
  wikitext-2-train.txt
  mt_bench.jsonl
```

Paths in each configuration are relative to that configuration file. Update `fp16_draft` in both draft configurations when using a different model path. The calibration split contains **128 training + 16 validation blocks**, each with 2,048 tokens.

See [data preparation](docs/reproduction.md#models-and-data) for download commands and supported calibration formats.

### 3. Prepare a draft

```sh
# Inspect the workflow, then quantize the draft.
opqspec plan --config configs/v1.json
CUDA_VISIBLE_DEVICES=0 opqspec run --config configs/v1.json

# Optional: calibrate the v1 scales against the FP draft.
opqspec plan --config configs/v2.json
CUDA_VISIBLE_DEVICES=0 opqspec run --config configs/v2.json

# Inspect the packed v1 model's storage.
opqspec inspect outputs/v1/model
```

v1 runs `prepare → quantize`. v2 reuses v1's weights and calibration blocks, then runs `prepare → teacher → align → verify`. Each run saves its resolved configuration and stage logs; completed stages can be resumed after their outputs are checked.

### 4. Profile the window and benchmark

The default [benchmark configuration](configs/benchmark.json) uses **two processes across three GPUs**:

| Process | Role | Logical GPUs |
|---|---|---|
| Rank 0 | EXL2 draft | 0 |
| Rank 1 | FP16 target, split into 20 + 20 decoder layers | 1, 2 |

First profile the pre-verification window on WikiText-2 calibration blocks:

```sh
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec profile --config configs/benchmark.json
```

This writes `outputs/benchmark-v1/window.json`. Set the following field in `configs/benchmark.json`:

```json
"window_profile": "../outputs/benchmark-v1/window.json"
```

Then evaluate MT-Bench first turns:

```sh
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec benchmark --config configs/benchmark.json
```

Each invocation writes a new `outputs/benchmark-v1/run_*.json`. The default protocol uses batch size 1, greedy decoding, and 256 output tokens per question. Timing includes prefill, drafting, verification, and communication; model loading and warmup are outside the timed region.

| Report field | Meaning |
|---|---|
| `summary.MAT` | Accepted draft proposals per completed logical cycle; excludes corrective and bonus target tokens |
| `summary.tokens_per_second` | Total emitted tokens divided by total wall time |
| `summary.target_calls` | Target forward calls during measured generation |
| `questions[].output_ids` | Generated token IDs for each question |

For v2, use a separate benchmark configuration and profile its window with the aligned draft. The [comparison recipes](docs/reproduction.md#controlled-comparisons) cover EXL2, v1/v2, PEARL, pre-verification, and AR.

## Documentation

| Resource | Contents |
|---|---|
| [Method](docs/method.md) | Candidate scores, allocation, PQD, and ordered verification |
| [Reproduction guide](docs/reproduction.md) | Data preparation, configuration fields, comparison recipes, and timing protocol |
| [Paper on arXiv](https://arxiv.org/abs/2612.16478) | Full manuscript and appendices, including quantization analyses, verification algorithms, and learned-draft experiments |
| [Third-party credits](THIRD_PARTY.md) | ExLlamaV2, PEARL, FastChat, and their licenses |

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover scoring, scale gradients, frozen integer tensors, calibration splits, workflow routing, and ordered commitment with cache rollback. The v2 `verify` stage also reloads the exported draft through the native CUDA backend.

## Citation

```bibtex
@inproceedings{ma2027opqspec,
  title={Outlier-Preserved Quantization for Speculative Decoding},
  author={Ma, Ziyang and Zhang, Zihong and Li, Zuchao and Qi, Baoyuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  eprint={2612.16478},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.16478}
}
```

## Acknowledgments

OPQSpec builds on [ExLlamaV2](https://github.com/turboderp-org/exllamav2) and [PEARL](https://github.com/smart-lty/ParallelSpeculativeDecoding), with conversation templates and MT-Bench from [FastChat](https://github.com/lm-sys/FastChat). See [third-party credits](THIRD_PARTY.md).
