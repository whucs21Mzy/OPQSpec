# OPQSpec

Code for **Outlier-Preserved Quantization for Speculative Decoding**, AAAI 2027.

OPQSpec quantizes draft models for speculative decoding, balancing token acceptance with execution cost. Activation-weighted reconstruction, cosine similarity, and feature KL guide mixed-precision allocation against the full-precision draft. During inference, pre-verification overlaps low-bit drafting with target verification.

![OPQSpec framework: mixed-precision draft quantization and parallel pre-verification](docs/assets/overview.png)

*Overview of OPQSpec: acceptance-oriented draft quantization and parallel verification.*

[Supplementary material (PDF)](docs/OPQSpec-supplement.pdf) provides experiment protocols, additional quantization analyses, learned-draft results, and verification algorithms.

| Version | Draft preparation | Inference format |
|---|---|---|
| v1 | Outlier, cosine, and channel-KL scoring for mixed-precision allocation | EXL2 |
| v2 | v1 followed by FP-draft alignment of stored group scales | EXL2 |

Both versions use the same decoder. The target remains in FP16. v2 exports its calibrated scales into the existing EXL2 tensors.

## Installation

Python 3.10, a CUDA toolkit compatible with PyTorch, and an NVIDIA GPU are required for quantization and inference.

```sh
git clone https://github.com/whucs21Mzy/OPQSpec.git
cd OPQSpec
python -m venv .venv
. .venv/bin/activate
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -e '.[data,bench]'
pip install ninja
pip install --no-build-isolation 'exllamav2 @ git+https://github.com/turboderp-org/exllamav2.git@da07facd10b5c7f35b03664c41a3090c9f093de5'
```

ExLlamaV2 supplies quantization kernels and packed-weight inference. OPQSpec supplies the candidate score, shared allocation settings, alignment, and verification window.

## Prepare the drafts

Set the model and calibration paths in `configs/v1.json`. Paths are relative to the configuration file. Calibration accepts a text file, a table with a `text` column, or token IDs in safetensors format.

```sh
opqspec plan --config configs/v1.json
CUDA_VISIBLE_DEVICES=0 opqspec run --config configs/v1.json
CUDA_VISIBLE_DEVICES=0 opqspec run --config configs/v2.json
```

v1 writes `outputs/v1/model`. v2 reuses those weights and calibration blocks, then writes `outputs/v2/aligned_model`. The default split contains 128 training blocks and 16 validation blocks of 2,048 tokens. Alignment uses the full-precision draft as teacher.

Individual stages are available through `--stage prepare`, `quantize`, `teacher`, `align`, and `verify`. Completed stages are reused after checking their output hashes. Logs and the resolved configuration are saved in each run directory.

Set `quantization.method` to `exl2` in a separate v1 configuration for the MSE control. It uses the same candidate pool, allocation search, calibration tokens, and bit budget.

## Profile and benchmark

`configs/benchmark.json` assigns the draft to logical GPU 0 and the FP16 target to logical GPUs 1 and 2. `target_layers` gives the number of decoder layers on each target GPU.

```sh
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec profile --config configs/benchmark.json
```

Set `window_profile` to the generated `window.json`, then run:

```sh
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=2 \
  -m opqspec benchmark --config configs/benchmark.json
```

The benchmark uses MT-Bench first turns, batch size 1, greedy decoding, and a fixed output length. Timing includes prefill and verification. Each invocation saves a new `run_*.json` with output token IDs, MAT, throughput, target calls, and GPU allocation. Use `method: "pearl"` for PV=1 or `method: "ar"` for target autoregression. For v2, change `draft` and `output_dir` while keeping the remaining settings fixed.

See [method details](docs/method.md) and [reproduction settings](docs/reproduction.md).

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover score computation, scale gradients, frozen integer tensors, calibration splits, version routing, and ordered commitment with cache rollback. The `verify` stage checks aligned exports through the native CUDA backend.

## Citation and credits

```bibtex
@inproceedings{ma2027opqspec,
  title={Outlier-Preserved Quantization for Speculative Decoding},
  author={Ma, Ziyang and Zhang, Zihong and Li, Zuchao and Qi, Baoyuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

The implementation builds on ExLlamaV2 and PEARL. See [third-party credits](THIRD_PARTY.md).
