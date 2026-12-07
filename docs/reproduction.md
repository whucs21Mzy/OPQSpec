# Reproduction settings

The supplied configurations use a Llama-2-7B draft and an unquantized Llama-2-13B target.

| Setting | Value |
|---|---|
| Draft hidden-weight budget | 3 bpw |
| Output-head option | 6 bits |
| Score weights: outlier / KL / cosine | 0.6 / 0.1 / 0.3 |
| Feature temperature / saliency exponent | 10 / 1.5 |
| Calibration | WikiText-2, 128 train + 16 validation blocks |
| Block length / measurement blocks | 2,048 / 16 |
| Target precision | FP16 |
| GPU layout | 1 draft + 2 target, 20 target layers each |
| Draft window / default PV | 19 / 3 |
| Workload | MT-Bench first turns, batch 1, greedy |
| Output length | 256 tokens, fixed length |

Place the official MT-Bench JSONL questions in `data/mt_bench.jsonl`. Model and dataset files are supplied by the user. For a different model pair, update the paths and target layer counts, then profile the verification window on calibration data.

For a quantization comparison, keep the target, question order, output budget, PV, and GPU assignment fixed across EXL2, v1, and v2. For a scheduling comparison, keep the draft checkpoint fixed and compare `method: "pearl"` with `method: "pv"`.

Run each benchmark in a new process for each timing repetition. Rotate method order across repetitions. Each result records the actual configuration and generated tokens. Compare output token IDs as well as acceptance and wall time.

Use the same target placement for AR. Its active GPU count excludes the idle draft GPU. With two target GPUs, per-GPU efficiency is `(SD throughput / 3) / (AR throughput / 2)`.

The original model files and calibration inputs remain unchanged. Run directories contain the prepared blocks, quantization measurements, exported weights, alignment reports, and reload checks needed to inspect each result.
