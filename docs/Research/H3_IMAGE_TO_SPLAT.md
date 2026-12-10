# H3-Image-to-Splat (tazmannner): what it is and what the engine runs of it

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

## Pipeline (workflow 1, "Stage 1")

1. H3-Image edits the input photo onto a floorless, shadowless mid-grey void (6 steps, CFG 1).
2. **Ring 1, eye level:** FL2VA with the void still as both the first and the last frame, scaled to 1.0 MP on a 32
   grid (832 x 1248 for 2:3), 124 frames, 20 steps, euler, `beta57` schedule, CFG 1, sigma shift 12 video / 3 audio.
   The prompt asks for one 360-degree eye-level orbit that passes the subject's right side, back and left side.
3. BiRefNet mattes every frame.
4. A coarse splat (VGGT cameras, 6k MCMC iterations, 200k gaussians) is trained from ring 1.
5. Rings 2 to 4 (+45 degrees, +65 to 84 degrees, -42 degrees): depth-clay camera guides are rendered from the coarse splat,
   H3-Image redraws a target-angle anchor, and Ref2VA generates each ring with that anchor pinned to frames 0 and -1
   (`MiniMaxH3AddGuide`), then RelayVSR x2 and BiRefNet.
6. The full-sphere splat is trained from all four rings (30k MCMC iterations, 450k gaussians, SH 1).

Stage 2 re-renders five rings from the splat, redraws them at 2 MP and fine-tunes the splat (30k iterations, 650k gaussians).

## What the engine runs: the ring 1 orbit

`hartsy video --preset h3-splat-orbit --init-image subject.png -m minimax-h3 -o out/`.

`H3SplatOrbit` (`src/HartsyInference.Engine/Features/H3SplatOrbit.cs`) sequences the existing services and adds no
model code. The video service runs H3 FL2VA and the vision service runs BiRefNet-matting. It writes the usual frame folder
and `video.mp4`, and beside them:

- `still.png`: the still both keyframes used.
- `rgba/frame_NNNN.png`: every frame with its matte as alpha, numbered like the RGB frames.
- `cameras.json`: the nominal camera of each frame. Azimuth runs 0 to 360 evenly from the input view, passing the
  subject's right side at 90; elevation is 0. These are the angles the prompt asks for, not cameras solved from the
  frames. Upstream solves them with VGGT.
  On the recorded orbit the video does not turn evenly, so they are not
  usable as training poses ([pose check](H3_SPLAT_HALF_PLAN.md#p0-pose-check-failed-2026-12-09)).

Explicit flags (`--steps`, `--frames`, `--width` with `--height`, a prompt) override the preset. `--no-void-prep` uses the
input as the still, for a subject that is already on a plain grey background.

- **Model.** The preset runs only the dense MiniMax-H3 FL2VA model. The CLI refuses another family by name before anything
  loads or downloads. Before the still is made, the engine plans the request and refuses a checkpoint whose profile is not
  dense FL2VA: Ref2VA, T2VA, a Turbo/PDD/VSA build with its own schedule, or an unidentified build. An unidentified FL2VA
  build can be bound with a profile sidecar.
- **Refused options.** `--end-frame` (the orbit ends on its first frame), one of `--width`/`--height` alone (it would
  change the aspect), `--chain-frames`/`--chain-seconds` (the cameras assume one orbit), and `--restore` (it would change
  the frames after they are matted).
- **Order on disk.** The BiRefNet checkpoint is fetched or checked before generation. The RGB frames, `video.mp4`,
  `still.png` and `cameras.json` are written before matting, and each RGBA frame is written as soon as it is matted, so a
  matting failure keeps the orbit and the frames matted before it.
- **Audio.** H3 generates a soundtrack with the frames. The preset does not write it (no `audio.wav`, a silent
  `video.mp4`), as the upstream workflow drops it.
- **Matting needs the GPU.** BiRefNet-matting takes about 4.5 minutes per 1024 x 1024 frame on the CPU (measured below),
  so the 124 frame mattes would take about 9 hours there.

### Differences from upstream

| Upstream | Engine | Why |
|---|---|---|
| Void still from an H3-Image edit | The input composited on mid-grey (127.5) through its BiRefNet matte | The H3-Image recipe has no edit path yet (`MiniMaxH3ImageRecipe`, phase 5b). The composite keeps cast shadows and floor contact that the edit would remove. |
| `beta57` schedule | H3's own joint audio-video schedule | The H3 video pipeline refuses every other sampler and schedule (one forward drives both streams). |
| 832 x 1248 for a 2:3 still | 800 x 1216 | Held to H3's area cap (`MiniMaxH3Geometry.ClampToMaxArea`, 768 x 1344), which the engine applies to every H3 generation. |
| BiRefNet-general | BiRefNet-matting (`ZhengPeng7/BiRefNet-matting`, already in the catalog) | No new checkpoint. Same architecture family; not compared. |

## Not ported

The plan for this half, its failed first step and why it is on hold: [H3_SPLAT_HALF_PLAN.md](H3_SPLAT_HALF_PLAN.md).

Everything after ring 1: VGGT-1B, a Gaussian-splat rasteriser, splat training (forward and backward passes, MCMC
relocation, pose refinement), the guided rings 2 to 4 (they need splat renders), RelayVSR, the Stage 2 polish and its
custom nodes. Porting them needs new kernels and a training loop, well over the wire-in budget of a model session.

## Evidence

Only what ran is recorded here.

- CPU unit tests without weights (`H3SplatOrbitTests`, `VideoPresetGateTests`): the prompt is byte-identical to the
  upstream node (sha256), the settings match the workflow, the canvas rule matches ComfyUI's on three aspect ratios,
  and the tests cover the camera path, the request sent to the video service, the matte calls and the files written.
- Real BiRefNet-matting weights on the CPU (`H3SplatOrbitRealMatteTests`, gated), 2026-12-09: the void still and the
  per-frame mattes for a generated 1024 x 1024 full-body character. Four BiRefNet passes (the still and three frames)
  took 1079 s on the CPU; foreground coverage was 0.272. The alpha was inspected by eye: one clean silhouette, with the
  hair, fingers and coat hem kept. The H3 generation was not run: a stand-in returned the still and its mirror image as
  frames. The CPU was used because the shared GPU was taken.
- The full preset on the GPU box's RTX 4090, 2026-12-09 (PR #1720 merged with #1722 at `a05e673f8`, CUDA, seed 42):
  `minimax_h3_fl2va_pruned_fp8_scaled.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, the fp16 video VAE
  and BiRefNet-matting, on a generated full-body character (`portraits/fullbody-character.png`, square, so 992 x 992).
  124 frames, 20 steps: the DiT streamed per call (6.8 GB short of resident), 241.5 s per step (steps 2 to 20), peak
  15.6 GB, 123 frame mattes at 16.9 s each, wall 1:56:10. Smaller runs: 39 frames at 10 steps, 27.8 s per step, wall
  17:43; 22 frames at 512 x 512, 4 steps, resident 1.40 s per step and streamed 6.7 s per step. The GPU Agent looked at
  frames 1, 31, 62, 93 and 124: the camera goes front, side, back, other side and front again, the character stays the
  same, the last frame matches the first, and the mattes are clean on grey. Not checked: the frames in between, motion
  smoothness, matte edges at full resolution. No parity or quality claim.
