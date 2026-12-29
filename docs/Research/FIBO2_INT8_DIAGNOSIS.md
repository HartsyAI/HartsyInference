# Fibo 2.0 int8 comparison

The 23.53 dB gap remains unexplained. PSNR differences cannot be added to apportion error.
These runs use a single image and do not measure quality.

## Setup

- Prompt: "A red bicycle leaning against a white wall in a sunlit courtyard, photorealistic." 1024×1024, 50 steps, CFG 5, seed 42, one image per run, RTX 4090 (24 GB).
- Quantized checkpoint: `diffusion_models/fibo2_dev_int8_convrot.safetensors` (sha256 `063dd397…`), int8_tensorwise with ConvRot 256, 215 int8 linears, per-row F32 scales.
- Dequantized reference (export): the int8 weights widened to BF16 with the ConvRot inverse, written by `Fibo2Int8DequantExportTests`. Export sha256 `efbb7082…`. 674 tensors: 634 BF16 (names match `fibo2_dev_bf16.safetensors`, 0 shape or dtype mismatches) and 40 extra U8 `comfy_attention.config` hints.
- Engine head for E2 and E3: `86b99c7e8ac5a2082d12ff14660eb22e6f0fb12f` (main), as specified for JOB BJ. Confirm it from the `driver.log` of each run before the pairs are read. AV int8 and AV bf16 ran `1ce13303a`.
- Encoder: the int8 encoder is `text_encoders/fibo2/comfy-org/qwen3vl_4b_int8_convrot.safetensors` (sha256 `32de113c…`). The bf16 encoder is the one the bf16 build loads. Which encoder the 2026-11-26 bf16 run (AV) used is taken from the peer's job notes, not from its log, and is marked as such below.

## Runs

| Run | DiT weights | Encoder | Result |
|---|---|---|---|
| AV int8 (2026-11-26) | int8 kernels on the int8 checkpoint | int8 | 117 s, engine peak 12,902 MiB |
| AV bf16 (2026-11-26) | bf16 `fibo2-dev` | bf16 (per peer notes; not in the AV log) | 211 s, engine peak 20,394 MiB |
| E2 (2026-11-27) | the export, BF16, through the bf16 path | int8 (named in the log) | rc 0, 114 s, peak 21,246 MiB; PNG `08e65a49…` |
| E3 (2026-11-27) | `fibo2_dev_bf16.safetensors`, real bf16 | int8 (named) | rc 0, 192 s, peak 21,242 MiB; PNG `20080d8e…` (same hash as the earlier E3 run) |

E2 and E3 both run the bf16 path, so they differ only in the DiT weights.

## PSNR (average over channels, dB)

| Pair | dB | What it differs by |
|---|---|---|
| A. E2 vs AV int8 | 29.30 | DiT weights (export against int8 kernels); encoder equal (both int8) |
| B. E2 vs E3 | 25.99 | DiT weights only: export against released bf16; encoder equal (both int8); path equal (both bf16) |
| C. E3 vs AV bf16 | 23.25 | Encoder only, if AV bf16 used the bf16 encoder (peer notes); DiT equal (both bf16) |
| Ref. AV int8 vs AV bf16 | 23.53 | DiT and encoder both (the original gap) |

## Confounds and discriminating checks

- The BF16 export truncates (`Int8ConvRotCodec.DequantToBf16`, `TensorCasts.F32ToBf16Bits`).
  `tools/fibo2-int8-diagnosis/independent_dequant.py` measured worst error 7.618e-03 of tensor
  max against 7.828e-03 allowed. Pair A (29.30 dB, target ≥40) mixes that bias with different
  GEMM arithmetic. Repeat with nearest rounding before attributing the gap to kernels.
- Pair B (25.99 dB) includes the same truncation. Check both E heads in `driver.log`, the dropped
  `comfy_kitchen_int8` hint warning and `numerics.int8AttnV2=false` in all logs.
- Pair C (23.25 dB) isolates the encoder only if the assumed BF16 encoder and equivalent heads
  are confirmed. Check the AV log or name the encoder explicitly on rerun.
- Compare the same file with ComfyUI. To find the first divergence, save step latents on identical inputs.

## Evidence

- E2, E3: `/home/hartsy/evidence/peer-job-bj-2026-11-27/` (peer job BJ; export sha256 `efbb7082…`, checked by the peer).
- Independent dequant check: job BM, `/home/hartsy/evidence/peer-job-bm-2026-11-27/` (exit 0; worst 7.618e-03 at `layers.32.feed_forward.w13.weight`, bound 7.828e-03).
- AV int8 and AV bf16: `/home/hartsy/evidence/peer-job-av-2026-11-26/` (reported by the peer; not re-verified here).
- Plan: `rmbg-fibo2-int8-diagnosis.md` in the side-session notes.
