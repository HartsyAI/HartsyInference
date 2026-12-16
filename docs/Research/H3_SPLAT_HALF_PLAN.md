# H3-Image-to-Splat: plan for the splat half, and why it is on hold

Written 2026-12-09. Nothing here is built. [H3_IMAGE_TO_SPLAT.md](H3_IMAGE_TO_SPLAT.md) describes the upstream workflow and the
part the engine runs (the ring 1 orbit). This page covers what comes after: turning the orbit's frames into a Gaussian splat.

**Status: on hold.** The first step, a camera-pose check on a real orbit, failed. See [P0](#p0-pose-check-failed-2026-12-09) and
the [recommendation](#recommendation).

Line counts are estimates of new C# and CUDA without tests; tests add about 40%. Facts about gsplat were read from its `main`
at `512d366b` on 2026-12-09, unless marked *unchecked*.

## What is missing

The upstream workflow's first stage, after ring 1:

1. Solve the cameras with VGGT-1B.
2. Train a coarse splat (gsplat MCMC, 6k iterations, 200k gaussians).
3. Render depth-clay guides from it.
4. Generate rings 2 to 4 (+45, +65 to 84 and -42 degrees) with Ref2VA and a redrawn H3-Image anchor, then upscale and matte.
5. Train the full-sphere splat (30k iterations, 450k gaussians, SH 1, pose refinement).

The engine only runs inference. Its one trainer is `WakeHeadTrainer`, a 213k-parameter CPU classifier with a hand-written
backward pass. A splat optimiser with GPU backward kernels would be a new kind of capability, not a model port. That is the
main cost.

## What can be reused

| Need | Owner | Reuse |
|---|---|---|
| Splat container and PLY | `ThreeD/Geometry/GaussianSplatCloud.cs`, `GaussianSplatActivations.cs`, `ThreeD/Io/PlyWriter.cs` | As is |
| Camera solve | `Vision/DepthAnything3/` (any-view DA3, at most 8 views per call) | Candidate pose source; see P0 |
| VGGT-1B, if needed | DA3's DINOv2 blocks, DPT head and `Da3CameraDecoder` (the same 9-value pose encoding) | Partial; the alternating attention and camera trunk are new |
| Starting points | DA3 depth and camera, back-projected | New glue only |
| Guided rings | `MiniMaxH3Masking.cs`, `VideoInputManifest.cs` guides, Ref2VA, `H3SplatOrbit.cs` | The guide path exists |
| H3-Image anchor edit | `MiniMaxH3ImageRecipe.cs` | Not yet: editing is its open phase 5b |
| Upscaling | `real-esrgan-x2plus` in the catalog | Stands in for RelayVSR, which the engine does not have |
| Splat rasteriser, device sort and scan, Adam, SSIM loss | none | New |

`ThreeD/Geometry/Ops/Rasterizer.cs` and `ThreeD/Paint/ViewRasterizer.cs` draw meshes on the CPU. They are a pattern to follow, not
splat rasterisers.

## P0: pose check, failed (2026-12-09)

**Question.** Can Depth Anything 3 recover the cameras of a generated H3 orbit well enough to train on?

**Run.** Engine `742e18a28`, CUDA, RTX 3060, on the 124-frame 992x992 orbit recorded in
[H3_IMAGE_TO_SPLAT.md](H3_IMAGE_TO_SPLAT.md#evidence). Each solve takes 8 frames:

- **Ring set:** frames 1, 16, 32, 47, 63, 78, 94, 109.
- **Seam set:** frames 109, 113, 117, 121, 124, 1, 5, 9.

DA3-SMALL was the gating model because its CUDA lane is verified. DA3-BASE ran as a second opinion: it has CPU parity on one to
three views, and its CUDA lane has not been compared with a reference. The job and script are `jobs/h3-splat-pose-check-gpu-jobs.md`
and `jobs/h3-splat-pose-check.py` on the `manager/gpu-box-jobs` branch. The result files are on the GPU box and are not pushed.

| Measure | Gate, set before the run | DA3-SMALL (gating) | DA3-BASE |
|---|---|---|---|
| Ring: off-plane RMS / radius | at most 0.05 | 0.0255 | 0.0066 |
| Ring: radius spread | at most 0.10 | 0.0469 | 0.0102 |
| Ring: largest look-at error | at most 10° | **94.1°** (frame 63; the others 18.8 to 28.9°) | 6.9° |
| Ring: steps all one way | yes | **no** | yes |
| Seam: rotation, frame 1 to 124 | at most 5° | 0.038° | 0.348° |
| Seam: centre gap / 1-to-5 step | at most 0.5 | **1.37** | **0.72** |
| Verdict | both sets pass | **FAIL, both** | ring passes, seam fails |

**The recovered path.** Azimuth from frame 1, in degrees:

| Frame | Nominal | SMALL | BASE | SMALL − BASE |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |
| 16 | 43.9 | 7.7 | 8.9 | −1.3 |
| 32 | 90.7 | 65.7 | 59.3 | 6.4 |
| 47 | 134.6 | 117.4 | 110.8 | 6.6 |
| 63 | 181.5 | 165.3 | 159.0 | 6.3 |
| 78 | 225.4 | 252.8 | 198.8 | **54.1** |
| 94 | 272.2 | 314.5 | 330.2 | −15.7 |
| 109 | 316.1 | 360.0 | 359.5 | 0.5 |

### What it shows

- **SMALL is out.** It places frame 63, near the back view, facing 94° away from the ring centre. No adjustment to the gates
  changes that.
- **The orbit does not turn evenly.** Both models put frames 1 to 16 at about 8° of turn, not 44°, and both have the turn finished
  by frame 109. The nominal angles in `cameras.json` are therefore not usable as training poses: BASE differs from them by up to
  63° after the best constant offset.
- **The back-to-front half is unsettled.** The two models agree within 7° up to frame 63, then differ by 54° at frame 78. BASE needs a
  131° jump between frames 78 and 94. The poses alone do not say whether BASE is wrong there or the video really moves that fast.

### Three gates were badly designed

The verdict stands as recorded, but these limit what it proves:

- **Seam gap.** It is scaled by the step from frame 1 to 5, expected to be 11.7°. The camera hardly moves there (0.028° in SMALL,
  0.250° in BASE), so the ratio divides by almost nothing. The 1.37 and 0.72 are noise and are not evidence against either model.
- **Seam rotation.** The near-zero angle is not evidence of a good solve either. Frames 1 and 124 are the same still by construction,
  so any model returns nearly the same pose for both.
- **Look-at and direction.** Look-at error is measured to the ring's centre, so a camera path with a constant tilt is charged for it:
  18.8° of SMALL's error is tilt. SMALL's "not one way" comes from a −0.03° step between two frames that do not move.

## Does BASE rescue it?

**Not on this evidence.** BASE is the only candidate left in the engine, and its ring is clean. Four things are open:

1. Frames 78 and 94, where it disagrees with SMALL and jumps 131°. A clean circle does not prove the positions along it.
2. Loop closure, which the seam set could not test.
3. Its CUDA lane, which has no reference comparison.
4. The number of poses. Training needs tens of cameras and DA3 takes 8 views per call, so the solves must be chained or the limit
   raised. Neither has been tried.

One corrected check can settle the first three, on a 3060 and without engine code:

- **Look first.** Open frames 63, 78, 94 and 109 and note which side of the subject each shows.
- **Two more BASE solves.** A dense one over frames 63, 70, 76, 82, 88, 94, 101, 109, and a shifted ring over frames 8, 24, 40, 55,
  63, 71, 86, 102.
- **One BASE solve on the CPU,** on the ring set, to compare with CUDA.
- **Pass:** azimuths at shared frames agree within 10° between solves, they match the side seen by eye, CPU and CUDA agree within
  1°, and look-at error is at most 10° measured to the point the optical axes meet. Steps under 1° count as standing still.

If BASE fails that, the splat half needs a different pose source. Upstream's is VGGT-1B: a 5.03 GB checkpoint under CC BY-NC 4.0
(`facebook/VGGT-1B`). A separate `VGGT-1B-Commercial` repository is gated with manual approval under its own licence, whose terms
were not read. Porting VGGT is about 1,000 lines in 2 PRs, and nothing yet shows that it solves this orbit better.

## Phases, if it is reopened

| Phase | Work | PRs | New lines | GPU |
|---|---|---|---|---|
| P1 | Splat rasteriser: CPU reference, then CUDA with a device sort and scan. Outputs colour, alpha and depth | 2 | 1,400 | 3060 |
| P2 | Backward rasteriser, Adam, L1 + SSIM loss, plain training loop | 2 | 2,100 | 3060 |
| P3 | MCMC relocation, growth and noise; per-camera pose refinement | 1 | 700 | 3060 |
| P4 | Coarse splat from ring 1: poses, starting points, 6k iterations, PLY and turntable | 1 | 450 | 3060; the orbit itself needs the 4090 |
| P5 | Guided rings 2 to 4, using the coarse splat's own render as the anchor and Real-ESRGAN | 2 | 1,000 | 4090, about 2 h per ring |
| P6 | Full-sphere training over all rings | 1 | 250 | 3060 |

- **To a first coarse splat (P1 to P4):** 6 PRs, about 4,650 lines. One eye-level ring never sees the top or the underside, so holes
  there are expected.
- **Whole first stage (P1 to P6):** 9 PRs, about 5,900 lines, and about 8 hours of 4090 time per subject. That takes the measured
  FL2VA ring (1:56:10) as the cost of each Ref2VA ring, which is unmeasured.
- **Optional:** H3-Image editing and VGGT bring it to 12 or 13 PRs and about 7,900 lines. RelayVSR would add at least 2 PRs.
- **Not recommended:** upstream's Stage 2 polish, which is mostly custom-node logic.

P1 has value alone: it could render previews for the splat models the engine already has.

**Memory.** A gaussian at SH 1 has 23 parameters. With its gradient and two Adam moments, 450k of them take about 166 MB. The rest is
training images and rasteriser buffers, so 12 GB should be enough (*estimate*).

**Checking against gsplat:**

- `gsplat/cuda/_torch_impl.py` has plain-torch projection and rasterisation, so the forward pass and, through autograd, its gradients
  can be compared on tiny scenes. Its `accumulate` imports `nerfacc`, a package that must be installed or whose two calls must be
  replaced in the reference script.
- `compute_relocation` calls a compiled CUDA function, so the MCMC relocation formula needs either a gsplat build or a hand
  derivation.
- Gradients also get finite-difference checks in C#.
- Training is stochastic, so the finished splat has no bit parity. The measure would be PSNR and SSIM on held-out frames.

## Licences

| Item | Licence | In the engine |
|---|---|---|
| DA3-SMALL, DA3-BASE | Apache-2.0 | yes |
| VGGT-1B | CC BY-NC 4.0 | no |
| gsplat (code only, no weights) | Apache-2.0 | no |
| MiniMax-H3 checkpoints | MiniMax H3 Community License, with regional limits | yes |
| Real-ESRGAN x2plus | BSD-3 | yes |
| RelayVSR x2 | Apache-2.0 | no |

## Recommendation

1. **Hold the splat half: build none of P1 to P6 on these poses.**
2. If it is reopened, first run the corrected BASE check above. Start P1 only if it passes; if it fails, choose between VGGT-1B with its
   non-commercial licence and dropping the splat half.
3. Keep the orbit preset as it is. For a splat from one image today, use the feed-forward models: Idol-turbo took 35 s and Idol 220 s
   at 50 steps in the CLI runs recorded in [MODEL_STATUS_3D.md](../Checklists/MODEL_STATUS_3D.md).
