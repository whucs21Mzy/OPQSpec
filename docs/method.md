# Method

## v1: mixed-precision quantization

The full-precision draft provides the reference activations. Candidate attention and MLP sublayers are scored by a weighted sum of:

- Exponentiated relative reconstruction error, weighted by output-activation magnitude.
- Exponentiated channel-softmax KL at feature temperature 10.
- Rescaled cosine similarity.

The default weights are 0.6 / 0.1 / 0.3 in that order; the saliency exponent is 1.5. Precision is assigned at the attention/MLP sublayer level. Both measurement and reconstruction use ordinary GPTQ Hessians.

The allocator uses the EXL2 candidate pool with 200 samples per stage, 10,000 annealing iterations, and a 0.998 cooling factor. The MSE control uses the same search settings. EXL2's native allocator seeds its own random generator.

`bits` specifies the hidden-weight budget; `head_bits` configures the output head separately. `opqspec inspect MODEL` reports weight-only and stored bpw for packed matrices, including group scales, permutations, and padded columns. Embeddings and norms are outside that denominator.

## v2: FP-draft alignment

v2 retains integer weight codes, scale codes, group assignments, and permutations. It learns bounded log gains for the existing `q_scale_max` tensors. The default gain range is [0.8, 1.25]. Forward and backward passes reconstruct weights through EXL2; the gradient uses a straight-through approximation for FP16 scale rounding.

The teacher is the full-precision draft. Its top-32 probabilities are renormalized and used in a cross-entropy objective against the student's vocabulary distribution. Checkpoints are selected by held-out teacher top-1 agreement, followed by cross entropy. The defaults are two epochs, learning rate 0.001, and squared-log-gain regularization 0.0001.

The exported model has the same tensor shapes, integer payloads, and storage budget as its v1 input. Export checks verify these properties. A native reload compares a held-out probe with the calibration model.

## Verification

The runtime overlaps draft generation with target verification. Unchecked tokens remain speculative. A rejection commits the accepted prefix and the target correction, discards dependent proposals, and crops the target cache before resuming drafting.

The pre-verification window is `min(gamma-1, max(1, floor(mean accepted length)))`. Profile it on WikiText calibration blocks before evaluating downstream tasks.

MAT counts accepted draft tokens per completed logical verification cycle; correction tokens are excluded. The parallel runtime combines the pre-verification part with its first post-verification part into one cycle. Output is clipped to the requested token budget; MAT records completed cycles in the measured execution. Throughput is total emitted tokens divided by total wall time.
