# Hunyuan3D 2.0 shapes

Source snapshot 2026-11-10. See [3D status](../Checklists/MODEL_STATUS_3D.md) for component, sampler and render checks.

## Sources pinned

| Item | Pin |
|---|---|
| Upstream code | `Tencent-Hunyuan/Hunyuan3D-2` `main` at `f8db6309` (2025-10-28), package `hy3dgen/shapegen` |
| Weights | `tencent/Hunyuan3D-2` revision `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`, not gated |
| Checkpoint | `hunyuan3d-dit-v2-0/model.fp16.safetensors`, 4,928,151,562 bytes, sha256 `360bc281fc956d4acac0c3d36d5ec0ebf8cdddbf4b8892e894d12419388d479b` |
| Header | 1645 tensors, all F16: `model.*` 652 (DiT), `vae.*` 266 (decoder only, no encoder or `pre_kl`), `conditioner.*` 727 (DINOv2-giant) |

## Licence: Tencent Hunyuan 3D 2.0 Community License Agreement

Read from the repository `LICENSE` (release date January 21, 2025). The Hugging Face copy at the pinned revision
differs only in whitespace.

- **Territory.** Worldwide excluding the European Union, United Kingdom and South Korea. The agreement "does not
  apply" there. Use, reproduction, modification, distribution or display of the Works, **or of Output**, outside the
  Territory is unlicensed (section 5c; Acceptable Use Policy item 1).
- **Scale.** If the licensee's products had more than 1 million monthly active users in the calendar month before the
  version release date, a separate licence from Tencent is required (section 4).
- **Outputs.** Tencent claims no rights in Outputs; the user is solely responsible for them (6d). Outputs are not Model
  Derivatives by themselves (1g).
- **No training other models.** The Works, Output or results must not be used to improve any other AI model (5b).
  Distillation or synthetic-data training that makes another model imitate the Works creates a Model Derivative (1g).
- **Distribution.** Only inside the Territory; recipients get a copy of the agreement; modified files carry change
  notices; a "Notice" text file is required for distribution other than through a Hosted Service (3a-3d).
  Section 3e requires disclosing the real provider of any service built on the Works and forbids implying Tencent
  endorsement.
- **Use restrictions.** The Acceptable Use Policy (last modified November 5, 2024) forbids, among others, military
  use (19), high-stakes automated decisions (14), unlabelled machine-generated content in a public context (12) and
  use outside the Territory (1). It must be included as an enforceable provision in downstream terms (5a).
- **Termination.** Tencent may terminate on breach; the user must then delete and stop using the Works (8b).
  Governing law and courts are Hong Kong SAR.

The engine is used personally here. A host that redistributes this model must carry the notice and territory terms.
Other Hunyuan3D checkpoints (2.1, mini, mv, Fast, Turbo) carry their own licence files, recorded when each is
verified.

## Sampler

Compare the final latent and outward face winding separately. Conditioner, DiT and VAE checks alone
miss both sampler and meshing errors. `Forward(latent, cond, sigma)` takes σ in [0,1]. The last
upstream interval has zero width at σ = 1 and its forward can be skipped.

## Variants (checked 2026-11-10)

Pins: `tencent/Hunyuan3D-2` `9cd649ba` (base, Fast, Turbo, turbo VAE), `tencent/Hunyuan3D-2mini` `f90a0f7d`, `tencent/Hunyuan3D-2mv`
`3a761b53`. None is gated. All three repositories carry the same Tencent Hunyuan 3D 2.0 Community License text (whitespace
differences only), so the terms above apply to every build below.

Each build is one `model.fp16.safetensors` (all F16, `model.*` DiT, `vae.*` decoder only, `conditioner.*` DINOv2-giant) plus a
`config.yaml`. What differs from the base config, read from the configs and the safetensors headers:

| Build | Size | Differences from base |
|---|---|---|
| Fast (`hunyuan3d-dit-v2-0-fast`) | 4,930,777,530 B | `guidance_embed: true`: adds `guidance_in.{in,out}_layer.{weight,bias}` (4 tensors, 1649 total). One forward per step, no CFG batch. |
| Turbo (`hunyuan3d-dit-v2-0-turbo`) | 4,930,777,530 B | Fast's DiT, plus `ConsistencyFlowMatchEulerDiscreteScheduler` with `pcm_timesteps: 100`. |
| mini (`hunyuan3d-dit-v2-mini`) | 3,819,958,234 B | 8 double + 16 single blocks, 512 latents, `scale_factor` 1.0188137. Same width, heads, DINO. |
| mini-Fast, mini-Turbo | 3,822,584,202 B | mini plus guidance embedding; mini-Turbo also feeds DINO at 1022 px and a 1022 preprocessor, which needs position-embedding interpolation: refused. |
| 2mv (`hunyuan3d-dit-v2-mv`) | 4,928,151,562 B | `DinoImageEncoderMV`: per-view DINO tokens plus a fixed sin/cos view embedding, views front, left, back, right in that order, any subset. DiT weights are the same shape as base. |
| Turbo VAE (`hunyuan3d-vae-v2-0-turbo`) | 407,410,402 B | Geo decoder narrowed to 512 with a `latents_proj` (1024 to 512), MLP ratio 1, no `ln_post` and no QK norm. Used by FlashVDM for every DiT. |

Sampler details (upstream `Hunyuan3DDiTFlowMatchingPipeline`):

- With `guidance_embed` the pipeline skips classifier-free guidance and passes `guidance_scale` to the DiT; the DiT adds
  `guidance_in(timestep_embedding(guidance))` to the timestep vector, with the same sinusoid and `time_factor` as the time.
  Upstream's gradio defaults are 5 steps for Turbo, 10 for Fast and 30 for the standard builds; the library default is 50.
- The consistency scheduler builds a 100-entry table `linspace(0, 1, 1000)[[0] + (arange(1, 100) * 10 - 1)]` and takes entries
  `floor(linspace(0, 100, steps, endpoint=False))`, so five steps run at sigma 0, 0.1992, 0.3994, 0.5996, 0.7998.
- FlashVDM (`FlashVDMVolumeDecoding`, mean mode): the coarse grid has `round(r0 / 4) * 4 - 1` cells per axis in 4x4x4 blocks, each
  block attending to the top 1024 of 3072 latents (256 of 512) chosen per head by the mean of every 100th query; finer levels
  evaluate a dilated band around sign changes, grouped into 6x6x6 spatial cells with the same selection from every 50th query.
  The finest grid is `r0 * 2^(levels - 1) + 1` points (253 per axis for octree 256: levels 63, 126, 252), and unevaluated points are NaN.

## Variant selection

Use distinct catalog ids `hunyuan3d`, `hunyuan3d-fast`, `hunyuan3d-turbo`, `hunyuan3d-mini`
and `hunyuan3d-mv`. Each selects files in its own folder. Read architecture from `config.yaml`.
The multi-view build conditions on up to four views.
