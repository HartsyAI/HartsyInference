# RMBG 3.0: evaluation protocol and measurements

Reference for every comparison: huggingface/diffusers `BriaFibo2Pipeline` @ `98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c`, the pipeline the model card names.
Tools: [tools/rmbg3-parity](../../tools/rmbg3-parity/README.md). Pins, weights and licence: [RMBG3_ARCHITECTURE.md](RMBG3_ARCHITECTURE.md). Status:
[MODEL_STATUS_VISION.md](../Checklists/MODEL_STATUS_VISION.md#rmbg-30).

## Protocol

1. **Inputs are saved, not seeded.** The reference draws the starting noise once (torch CPU generator, seed 0), saves it as float32 `(1, 32, H/8, W/8)` at the
   trained size, and the engine reads that file through `diagnostics.fibo2NoiseNpy`. A matched seed would not give the same tensor.
2. **Stages, in order** (stop at the first that disagrees and bisect it before looking further): trained size and crop; vision copy and grid; edit prompt string;
   token ids; the six text bundles; reference latent; sigma list; velocity at each of the 4 steps; final latent; decoded picture; the 8-bit matte.
3. **Floor first.** The tolerances for the transformer stages come from a bf16-vs-bf16 run (the engine's `rmbg3` against diffusers bf16), per stage, as relative RMS.
   `rmbg3-int8` is then bounded by its own measured drift from `rmbg3`. No tolerance is chosen before that run; a coherent-looking matte is not parity.
4. **Matte metrics** (`compare_alpha.py`): mean and RMS absolute difference and the maximum in 8-bit levels, Pearson, the share of pixels off by more than 2, 8 and
   32 levels, the foreground area ratio (above 1: the test matte is more inclusive), mean difference over the soft band (reference between 8 and 247), IoU at 128.
5. **Image set** (fixed, sha256 recorded in each run's json): `/e/Datasets/coco2017/jpg` photos `000000032887`, `000000054931`, `000000065350`, `000000084362`
   (the four of the 2026-11-25/26 GPU runs: 640x480, 427x640, 640x427, 640x480; `084362` is the one whose int8 alpha covers the sofa), plus the next four by sorted name
   (`088345`, `089556`, `128748`, `129492`), plus a 3:1 and a 1:3 centre crop of `032887` for the off-ratio case (upstream centre-crops to the trained aspect, then stretches
   the matte back to the source size). All are non-square, so the trained size differs from the source on every one but the squares. COCO ground truth in that folder is a
   semantic label map, not an alpha matte, so it is not a matte reference.
6. **Speed and memory** are compared like for like only on one card in bf16 (diffusers has no int8 and bf16 does not fit 12 GB). The 12 GB runs are engine-only. Peak memory
   is read from `nvidia-smi` and, for the engine, `diagnostics.vramTrace`; `nvidia-smi` shows dedicated memory only, so a slow successful run is not evidence of a fit.

## CPU preparation (2026-12-03)

The saved fixture checks trained size, shift and sigmas, edit prompt and expanded vision pads,
copy dimensions and PIL luma/resize. For RMBG, `Fibo2EditImages.Prepare(pilResampling: true)`
matches the reference cover-crop and vision copy byte for byte. Verify the reference before
applying this rule to other Fibo builds.

## Measured with the transformer (2026-12-03, one photo, RTX 3060)

**Reference:** diffusers `BriaFibo2Pipeline` at `98dfc1aa` (0.44.0.dev0), transformers 5.25.1, torch 2.7.1+cu126, in the `hartsy-ref:rmbg3-gpu` container on this PC's 3060 (sequential CPU offload, staged: encode, free the encoder, then the transformer), `tools/rmbg3-parity/dump_reference.py`. **Weights it ran on: a conversion of the ungated Comfy repack, not the gated diffusers-layout original, which was not read.** The transformer is `rmbg3_bf16.safetensors` converted by `convert_comfy_to_diffusers.py` (the Comfy SwiGLU padding from 9,728 to 9,536 is exactly zero on every tensor and was cut; the result has the Hub's 8,127,342,213 parameters and the diffusers model's key set and shapes; whether it equals the original bit for bit was not checked, and the fused-qkv row order is the engine loader's). Encoder: the Comfy `qwen3vl_4b_bf16.safetensors` (only the tied `lm_head` is absent). VAE: the ungated `FLUX.2-klein-4B` `vae/` (bf16), whose 250 float tensors equal the Comfy `flux2-vae.safetensors` rounded to bf16. Config and processor: `Qwen/Qwen3-VL-4B-Instruct` with the size limits of the public mirror's processor config; transformer config from the oid-matched mirror `ml-resources/RMBG-3.0` @ `e7c78ea` (reference only). Photo 000000032887 (640x480, trained size 1152x864, 3,888 tokens), noise seed 0 drawn by torch's CPU generator and saved (sha256 `033f3571...`); the engine read that file through `diagnostics.fibo2NoiseNpy`.

**Engine:** commit `acb12c58a` (PRs #1529 and #1531: PIL-form preprocessing and the stage dump), Release CLI, CUDA, `vision --mode matting`, with `diagnostics.fibo2StageDump`. `rmbg3` (bf16) and `rmbg3-int8`, each one run, warm. Stage comparison with `compare_stages.py` (relative RMS error = rms(engine - reference) / rms(reference); cosine):

| Stage | bf16 build | int8 build |
|---|---|---|
| text bundles (`[1, 6, 491, 7680]`) | 1.25e-1, cos 0.9922 | 1.28e-1, cos 0.9918 |
| reference latent | 3.0e-2, cos 0.99955 | 3.0e-2, cos 0.99955 |
| sigmas | 3.7e-8 | 3.7e-8 |
| velocity, steps 0 to 3 | 1.24e-2, 1.32e-2, 1.34e-2, 1.35e-2 (cos 0.9999) | 1.29e-2, 1.47e-2, 1.51e-2, 1.60e-2 (cos 0.9999) |
| latent after step 3 | 1.36e-2, cos 0.99991 | 1.67e-2, cos 0.99987 |
| decoded picture (`[1, 3, 864, 1152]`) | 2.4e-2, cos 0.99977 | 2.4e-2, cos 0.99977 |

Matte against the reference matte (`compare_alpha.py`): bf16 build Pearson 0.99952, mean absolute difference 1.67 levels, 22.0 % of pixels more than 2 levels apart, 0.75 % more than 8, 0.09 % more than 32, maximum 90, IoU at 128 0.9921, the engine matte carries 7.9 % more total alpha than the reference; int8 build Pearson 0.99949, mean 1.66, 21.9 % / 0.74 % / 0.10 %, maximum 114, IoU 0.9925, 7.9 % more alpha. The two engine builds are as close to the reference as to each other; the 7.9 % extra alpha is spread over low levels (IoU stays 0.992) and its cause is not diagnosed.

**Precision floor of the text bundles.** The same prompt and photo encoded by diffusers in float32 on the CPU (`encoder_floor.py`) differ from diffusers' own bf16 GPU encode by 1.24e-1 (cos 0.9923): the encoder stage's difference is the size of bf16's own error, not evidence of an engine error. The engine's bundles differ from the float32 ones by 1.11e-1 (cos 0.9939), and from the bf16 ones by 1.25e-1. The transformer then maps these inputs to velocities that agree to about 1.3 %, so the bundle difference does not dominate. This floor is for one photo and one precision pair; no pass line is derived from it, and a float32 engine encode (to separate the engine's own contribution) was not run.

## Three more photos (2026-12-03, RTX 3060)

Same method and weights as above, one run of the reference for all three (`ref-3photos`) and one engine run per build and photo on the saved noise; engine commit `acb12c58a`. Photos are COCO 000000054931 (427x640, trained 832x1248), 000000065350 (640x427, trained 1248x832) and 000000084362 (640x480, trained 1152x864). Reference timing on the 3060 with sequential offload: 190, 171 and 126 s per photo (first step 83 to 145 s including warm-up, then 13 to 17 s per step).

| Photo | build | velocity step 0 / step 3 | decoded picture | matte Pearson | IoU at 128 | mean abs diff (levels) | pixels > 8 levels apart |
|---|---|---|---|---|---|---|---|
| 054931 | int8 | 1.35e-2 / 1.38e-2 | 1.39e-2 | 0.99985 | 0.9954 | 0.43 | 0.99 % |
| 054931 | bf16 | 1.29e-2 / 1.20e-2 | 1.35e-2 | 0.99986 | 0.9958 | 0.42 | 0.92 % |
| 065350 | int8 | 1.38e-2 / 2.09e-2 | 1.85e-2 | 0.99980 | 0.9964 | 0.61 | 0.67 % |
| 065350 | bf16 | 1.29e-2 / 1.41e-2 | 1.75e-2 | 0.99983 | 0.9966 | 0.60 | 0.61 % |
| 084362 | int8 | 1.33e-2 / 2.08e-2 | 2.83e-2 | 0.99940 | 0.9959 | 1.71 | 0.40 % |
| 084362 | bf16 | 1.50e-2 / 2.26e-2 | 2.84e-2 | 0.99937 | 0.9962 | 1.71 | 0.40 % |

(Velocity columns are relative RMS error against the reference, `compare_stages.py`.) Across the four photos (three aspect ratios) the picture is the same: the per-step transformer output agrees to 1.2 to 2.3 %, the matte to Pearson 0.9994 to 0.9999. 084362 is the photo whose int8 cutout covered the sofa in the 2026-11-25 runs: the model gives two different mattes for it depending on the starting noise (next section), and the earlier runs' noise landed in the larger one. The earlier "alpha above 0 on 39.8 %" reading counted the engine's faint background (next section).

## Background offset

A decoded mean −0.9859 instead of −1.0003 in black regions inflated nonzero alpha.
Tiled VAE decoding changed GroupNorm and attention context. Check for a 2×3 tile log
and call `VaeDecoder.FullResolutionBlockedByMemory`. RMBG requests exact decode and
releases the denoiser if needed. On the gated `HARTSY_FLUX2_VAE` / `RMBG3_VAE_PROBE` case,
freeing ballast allowed a full-frame decode at RMS 0.00058, mean background offset 0.00052
against diffusers F32 (limits 0.002 each).

## The matte noise now follows torch's CUDA generator (2026-12-03)

The model card draws its noise with `torch.Generator("cuda").manual_seed(0)`. `TorchCudaNoise` reproduces that generator: Philox4x32-10 with cuRAND's float Box-Muller, in PyTorch's launch geometry (grid of `min(ceil(numel/256), SMs * maxThreadsPerSM/256)` blocks of 256 threads, four values per thread and iteration, the counter offset advancing per draw). It was checked against torch 2.7.1+cu126 `randn` on this PC's RTX 3060 (28 SMs, 1536 threads per SM): the first draw for four shapes (including a `[1, 32, 108, 144]` matte-sized tensor) and a second draw from the same generator agree to 1.5e-6 (`tools/rmbg3-parity/dump_cuda_randn.py` writes the fixture, `TorchCudaNoiseTests` reads it). **What this is not:** a tensor drawn on a GPU with a different multiprocessor count differs from this one (small tensors, which fit in one wave, do not), so torch's own "cuda seed 0" depends on the card. On a CUDA device the engine now reads the card's own multiprocessor count and threads per multiprocessor (`IBackend.LaunchLimits`, `cuDeviceGetAttribute`) and draws in that layout, so seed 0 is what torch draws on that card (the log says which layout was used; on this PC's 3060: 28 x 1536, and the CLI matte equals the saved-noise 3060-layout run, Pearson 0.99998). A device that exposes neither number (CPU, Vulkan) falls back to `Rmbg3Matte.UpstreamGpu`, 142 SMs x 1536 (an L40S), an assumption about which card the model card's numbers came from; only the 3060 layout was compared with a real card. `vision --seed N` (CLI, default 0) picks another seed; the Swarm extension does not pass a seed (its default is random, which would make cutouts unrepeatable), so Swarm uses seed 0 as before.

**Result on photo 084362** (int8 build, RTX 3060, saved noise of each layout drawn by this generator, matte alpha above 127 and Pearson against the stored diffusers matte for torch's *CPU* seed 0, which covers 10.8 %):

| noise | covers | Pearson to the stored matte |
|---|---|---|
| fixed L40S layout (142 SMs x 1536), seed 0: the fallback, and the old default | 37.0 % | 0.454 |
| 3060 layout, seed 0 (the default on this card now) | 15.3 % | 0.798 |
| RTX 4090 layout (128 SMs x 1536), seed 0 | 38.7 % | 0.443 |
| A100 layout (108 SMs x 2048), seed 0 | 10.7 % | 0.772 |
| H100 layout (132 SMs x 2048), seed 0 | 34.6 % | 0.495 |
| default layout, seed 1 | 20.2 % | 0.685 |

So the fixed-layout seed-0 noise does **not** land in the small mode on this photo: it is in the large one (child, cushions and cat), and which mode the card's recipe gives on 084362 depends on the GPU it ran on. The stored matte used for Pearson came from torch's CPU generator, a different noise from any row above, so these Pearson values show only how far each matte is from the 10.8 % one, not an error. The proper comparison for the 3060-layout row is the next section. Evidence kept locally, not committed.

## Diffusers and the engine on the same torch-CUDA noise (2026-12-03, RTX 3060)

**Setup.** Photo 084362, noise `torch.randn((1, 32, 108, 144), generator=torch.Generator("cuda").manual_seed(0), device="cuda")` drawn on this PC's RTX 3060 (28 SMs, 1536 threads per SM; torch 2.7.1+cu126) and saved as `000000084362.noise.npy`. It differs from the engine's C# draw of the same layout by at most 2.3e-6. Reference: diffusers `BriaFibo2Pipeline` at `98dfc1aa` in the `hartsy-ref:rmbg3-gpu` container (rebuilt from `Dockerfile.gpu`), sequential offload, `dump_reference.py --seed 0` reading that noise file, on the converted Comfy-repack weights (as in the sections above; the gated original was not read); 828 s wall. Engine: `rmbg3-int8`, Release CLI at the parent of the layout-from-the-card change, CUDA, once with `diagnostics.fibo2NoiseNpy` set to that file (plus the stage dump) and once with no noise file, where the engine drew the noise itself in this card's layout. One run each.

| | covers (alpha above 127) | alpha above 0 |
|---|---|---|
| diffusers | 15.28 % | 18.6 % |
| engine, on the file | 15.25 % | 16.3 % |
| engine, own draw (28 SMs x 1536) | 15.24 % | 16.3 % |

Matte against the diffusers matte (`compare_alpha.py`): engine on the file Pearson 0.99803, mean absolute difference 0.39 levels, 1.6 % of pixels more than 2 levels apart, 0.55 % more than 8, 0.22 % more than 32, maximum 252, IoU at 128 0.99356; engine on its own draw Pearson 0.99799, mean 0.39, IoU 0.99366. The engine's own draw and the file run differ from each other by a mean of 0.024 levels. So the engine reaches the same matte (the 15 % mode, not the child-only 10.8 % or the 37 % one) from the same noise, and its own draw on this card is the noise torch draws here.

Stage comparison (engine on the file against the diffusers dump, `compare_stages.py`, relative RMS): text bundles 1.38e-1 (cos 0.9905), reference latent 3.8e-2, velocity at steps 0 to 3 1.5e-2, 6.4e-2, 5.6e-2, 6.0e-2 (cos 0.9999 to 0.9980), latent after step 3 6.6e-2 (cos 0.9979), decoded picture 4.8e-2 (cos 0.9989). These are larger than the earlier same-noise run's 1.3 to 1.6e-2 per step (CPU seed-0 noise, previous section): on this noise the velocity error is 1.5e-2 at the first step and 5.6 to 6.4e-2 after it. That is not diagnosed (the matte on this photo sits between two modes, which may amplify differences; the int8 build against a bf16 reference and the first step's different inputs are both untested explanations). The mattes still agree to IoU 0.9936.

**Not measured:** the bf16 engine build on this noise; another photo; a card other than the 3060; the cause of the larger per-step error. Evidence kept locally, not committed.
