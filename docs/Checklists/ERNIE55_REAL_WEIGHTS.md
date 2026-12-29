# ERNIE-5.5-Flash-Base evidence

`baidu/ERNIE-5.5-Flash-Base` at `028544b2ffceea189b2d8768ed2b9d09b06f2343`.
The 128 shards contain 288,434,400,632 bytes, E4M3 FP8 with 128×128 F32 `weight_scale_inv`
grids. Sampled expert and MLP scales were powers of two. Multiply FP8 values by the stored
scale. The index maps 134,231 keys. The base model has no chat template. Text uses a plain
completion with the tokenizer's `<|ERNIE_MASK|>` prefix.

See the [pod runbook](ERNIE55_POD_RUNBOOK.md) for license, transfer and smoke gates and
[reference commands](../../tools/ernie5-reference/README.md) for reproduction. Real-dimension
CUDA and Vulkan fixtures agree with CPU on FP8 storage, BF16 projections, gated/VHA attention
and split-feature routing.

## CUDA and CPU torch comparisons

RTX 4090, 2026-11-16. Reference precision is the harness default. The short prompt is
`1,2,3,4,5` and the teacher-forced decode feed is `2551,7479,2811,1230,2810,4357,1298,36326`.
Final argmax was 1232 on both sides in each decode comparison.

| Run | Result |
|---|---|
| `580cd2a7d`, short prompt and feed | All 43 layers, all positions cosine ≥0.999, relative error 1.6e-6 to 9.1e-6 |
| `ERNIE_REAL_PRECISION=production` (TF32, #935), same sequence | Cosine ≥0.9999989, per-layer whole-stream relative error 9e-5 to 5e-4 |
| `2317bb2e3`, 2,300 IDs plus feed | Whole-stream cosine ≥0.99996 per layer. 22 positions fell below 0.999, minimum 0.924 at layer 42 position 2062. Load 138.7 s, prefill 512.1 s, decode 4.5–10.1 s per token |

The long input completes 18 HCA groups and selects 2,048 DSA keys from position 2176.
Layers 0–6 matched to eight decimal places. `compare.py --explain` with top-k files from
`f58204e00` traces the first router near tie to layer 7, position 1919 (gap 1.3e-6 of the
score spread). Later median errors reached 2e-3. A separate rise to 2.3e-5 in layer 35's
1792–1919 band remains unexplained. Indexer gaps fell below 1e-4 of the spread in 76 of 132
selecting positions. `--tie-margin` refuses this fraction.

## Generation and timing

- `1779786fb`, RTX 4090, driver 595.91.07, CUDA 13.2. Twelve tokenizer cases and eight CUDA
  parity tests passed. Greedy completion of “Large language models are” continued “ a type of
  artificial intelligence that can generate human-like text. They are trained on”. Load 140.5 s,
  prefill 174.5 s, 15 decode steps 208.8 s. VRAM peaked near 22.5 GB as repeated uploads promoted
  experts past the preload budget. No volume hash check or host RSS measurement.
- Cold resident profile with `ERNIE_REAL_RESIDENT=1 ERNIE_REAL_DECODE_STEPS=16` and
  `ERNIE_REAL_PROFILE` set to a directory. From `564d824da` to `f1b226734` (#926), prefill
  fell from 172.7 to 36.2 s and decode layer time from 171.2 to 49.3 s. Greedy IDs matched and
  repeated after step 8. Prefetch took 38.6 s. On a slower volume at `339aa8517` (#928),
  warm runs with 16 and 32 readers decoded in 62.2 and 61.8 s. Overlap gains remain unisolated.
- Four RTX PRO 6000 cards, 2026-11-20, `ERNIE_REAL_RESIDENT=1`, `ERNIE_REAL_STAGES=0,1,2,3`
  and `ERNIE_REAL_PRELOAD_EXPERTS=1`. Stages run sequentially. Load 2,146–2,162 s, 2,300-token
  prefill 127–131 s, decode 0.21–0.24 s per token at reference and production precision.
  No Python speed baseline or per-op profile. Remeasure after preload and host projection changes.

## Open

Production greedy output on the synthetic long prompt (`1000 + 37 i mod 90000`, six mask IDs)
repeated `1400,1308,1400`. Only prefill argmax 1423 matched both precisions. Replay the prompt
plus generated IDs with `--logits` and compare `choices.json` before attributing this to the model.

Verify the DeepGEMM indexer ReLU, compressor storage rounding, BF16 Hadamard output,
`csa_dense_mode` semantics, MTP parity and speculative decoding, long production inputs,
contexts beyond 2,308 tokens and Vulkan production GEMMs. Check memory admission and retained
expert weights under pressure. Host routing (split features and SiTU) and residual transfers
still need profiling.
