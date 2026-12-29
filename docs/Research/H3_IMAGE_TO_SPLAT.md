# H3-Image-to-Splat orbit and pose check

Sources, read 2026-12-09: the Hugging Face repository `tazmannner/H3-Image-to-Splat` at revision
`2027c9740ae34463a48d22da54d0642b497291cc` (README and the workflow JSON files), the GitHub repository
`tazmannner/ComfyUI-H3-Splat` (README, `requirements.txt`, the `lib/` listing), and ComfyUI's
`comfy_extras/nodes_minimax_h3.py` and `nodes_post_processing.py` (Comfy-Org/ComfyUI `master`).

## What it is

It is not a model. The repository holds no weights: a README, demo media and ComfyUI workflow files. Its card licence is
MIT, it is not gated, and its `library_name` is `minimax-h3`. The workflows chain models from other repositories, each
under its own licence:

| Stage | Models | Licence |
|---|---|---|
| Still on a grey void | MiniMax-H3-Image edit (int8 ConvRot), Qwen3-VL 32B text encoder | MiniMax H3 Community License |
| Orbit videos | MiniMax-H3 FL2VA and Ref2VA (int8 ConvRot), video VAE, DMAD 4-step LoRA in places | MiniMax H3 Community License |
| 2x upscale of the guided rings | RelayVSR x2 | Apache-2.0 |
| Mattes | BiRefNet-general (ComfyUI core background removal) | MIT |
| Camera solve | VGGT-1B | CC-BY-NC 4.0 (non-commercial) |
| Splat training | gsplat MCMC 3DGS in the custom node pack | Apache-2.0 (gsplat), MIT (pack) |
| Stage 2 polish | Ref2VA, RelayHires and FastDerope custom nodes, Real-ESRGAN x2, taeh3 | various (MIT, BSD-3) |

The MiniMax H3 Community License's default terms grant rights only outside the EU, the UK, the Republic of Korea and the
United States (see the `minimax-h3` and Duo catalog notes in `ModelCatalog.cs`).

The author's figures: 24 to 32 GB of VRAM, 92 GB of RAM, about 18 to 22 minutes per stage on an RTX 5090.

## Ring 1

`hartsy video --preset h3-splat-orbit --init-image subject.png -m minimax-h3 -o out/`

`H3SplatOrbit` uses dense FL2VA. It repeats the still as the final frame and writes RGB frames, a silent
`video.mp4`, `still.png` and nominal `cameras.json` before per-frame BiRefNet matting to `rgba/`.
A matting failure leaves earlier frames. Use `--no-void-prep` for an already isolated subject. Override
steps, frames, prompt or both dimensions together. End-frame, chaining and restore options conflict.

Compared with the workflow, BiRefNet-matting replaces general, the still is composited on 127.5 grey
instead of editing shadows away and H3's joint schedule replaces `beta57`. The area cap gives 800×1216
for a 2:3 still. The preset stops at ring 1. Nominal azimuths cannot train splats.

## Evidence

2026-12-09, CPU, `H3SplatOrbitRealMatteTests`. Four BiRefNet passes at 1024² took 1079 s,
coverage 0.272. A stand-in replaced H3 for this check.

RTX 4090 CUDA, `a05e673f8`, seed 42, `minimax_h3_fl2va_pruned_fp8_scaled.safetensors`,
`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, FP16 VAE and BiRefNet-matting. At 992²,
124 frames, 20 steps, wall time was 1:56:10 and peak 15.6 GB. Steps 2–20 averaged 241.5 s
streamed. Inspecting frames 1/31/62/93/124 confirmed an orbit only.

## Pose check

Hold splat training. On 2026-12-09, `742e18a28`, RTX 3060 CUDA, two eight-frame solves on this orbit
failed the original gates. Only SMALL had independent CUDA evidence.

- **Ring set:** frames 1, 16, 32, 47, 63, 78, 94, 109.
- **Seam set:** frames 109, 113, 117, 121, 124, 1, 5, 9.

| Measure | Gate, set before the run | DA3-SMALL (gating) | DA3-BASE |
|---|---|---|---|
| Ring: off-plane RMS / radius | at most 0.05 | 0.0255 | 0.0066 |
| Ring: radius spread | at most 0.10 | 0.0469 | 0.0102 |
| Ring: largest look-at error | at most 10° | **94.1°** (frame 63; the others 18.8 to 28.9°) | 6.9° |
| Ring: steps all one way | yes | **no** | yes |
| Seam: rotation, frame 1 to 124 | at most 5° | 0.038° | 0.348° |
| Seam: centre gap / 1-to-5 step | at most 0.5 | **1.37** | **0.72** |
| Verdict | both sets pass | **FAIL, both** | ring passes, seam fails |

The seam ratio divides by almost zero and endpoints share one still. SMALL's −0.03° reversal could
be noise, but 94° look-at error exceeds the 18.8° tilt. BASE jumps 131° between frames 78 and 94.
Both finish turning by 109. Before chaining solves beyond eight views, inspect 63/78/94/109 and
repeat BASE on 63/70/76/82/88/94/101/109 and 8/24/40/55/63/71/86/102. Require shared azimuth
agreement within 10° and visual consistency, CPU/CUDA within 1°, and look-at error ≤10° around
the optical-axis intersection. Treat <1° as stationary.

DA3-SMALL and BASE are Apache-2.0. The separate gated VGGT commercial licence remains unreviewed.
