# Parity verification

Search for a model or test with `rg -in 'model' docs/Checklists/Parity`. Read the matching section,
including failures and exclusions. [Catalog status](../SUPPORTED_MODELS.md) and [open work](MODEL_STATUS.md)
are separate. Reports describe specific builds. Some old tests and fixtures were retired on 2026-08-06.

| Scope | Evidence |
|---|---|
| Speech, music, codecs, isolation, EEG | [Audio](Parity/Audio.md) |
| Generation, editing and conditioning | [Image](Parity/Image.md) |
| Matting, depth and restoration | [Vision](Parity/Vision.md) |
| Mesh, texture and splat | [3D](Parity/3D.md) |
| Video | [General](Parity/Video.md) · [LongCat and block sparsity](Parity/LongCat.md) · [MovieRoll](Parity/MovieRoll.md) · [FastFrames](Parity/FastFrames.md) |
| Interactive rollouts | [World](Parity/World.md) |
| Text, encoders, VLMs, embeddings | [LLM](Parity/LLM.md) · [DeepSeek-V4.1, Hy4, Maxwell and Sage](Parity/MoE.md) · [Qwen4](Parity/Qwen4.md) |
| Duo v1 | [Reference comparisons](Parity/Duo.md) · [Product runs and engine checks](Parity/Engine.md) |
| Debugging | [Model-specific diagnostics](Parity/Diagnostics.md) · [Troubleshooting](TROUBLESHOOTING.md) |

## How to verify

1. Match a release and file revision to the loader's keys, shapes and dtype. Check access terms.
2. Save fixed inputs and expected outputs from the pinned upstream implementation. Identify any
   reimplementation, fallback or substitution. Compare individual stages before full generation.
3. Set acceptance criteria before running. Keep matching inputs, weights, settings and seeds.
   For long autoregressive runs, compare teacher-forced logits. A small argmax flip changes later inputs.
4. Record date, model variant, checkpoint pin, backend, device, precision, reference, metric,
   tolerance, result and gaps in the appropriate file. Link from status instead of copying measurements.

Historical symbols label the **scope described**. ✅ may cover one component or a visual check.
🔬 means partial evidence. 🔧, 🚧, ❌ and ⛔ flag pending work, scaffolds, missing coverage or blockers.
Synthetic tests, skipped checks, coherent output and consumer runs cannot establish full numerical parity.

## Run constraints

- Run heavy tests individually. Abort below 2,500 MB free RAM. Cast only the reference submodule
  under test to F32. For long sequences use a KV cache. Follow [test lanes](../CODE_STYLE.md#testing).
- Historical audio guides used linear/attention F32 maxAbs around 1e-4 (pass ≤5e-3), BF16 and
  deep logits around 1e-2, and codec STOI >0.95. Preserve the specific test's bound.
- CPU rollout previously corrupted the heap for Oasis, Matrix-Game 2/3 and GameCraft.
  Their retired tests give no assurance of a fix. Revalidate in isolation. LTX-2's F16 GPU
  weights also failed on CPU.
