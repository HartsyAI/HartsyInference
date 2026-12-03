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

## Measured (2026-12-03, CPU, no model weights)

`prep_reference.py` ran in the reference container (diffusers 0.44.0.dev0 at the pinned commit, transformers 5.25.1, torch 2.7.1 CPU, Pillow 13.0.0) on 12 synthetic
pictures (an integer formula; the same pictures are rebuilt in the C# test). The Qwen3-VL processor is the ungated `Qwen/Qwen3-VL-4B-Instruct` one with the image size limits
of the public mirror's `processor_config.json` (`ml-resources/Fibo-2.0-edit-turbo` @ `fce030b`, 3,136 to 1,605,632 pixels); it was not read from the gated original.
`Rmbg3PrepParityTests` (50 tests, CPU) compares the engine against that fixture:

| Stage | Result |
|---|---|
| Trained size (`TrainedSize`) vs `get_image_size`, 12 source sizes | equal |
| Dynamic shift `mu` and the 4-step sigma list | `mu` equal to 1e-12; sigmas equal to float32 rounding (relative difference under 1e-6); not bit-equal, because the engine shifts with its static float32 arithmetic |
| Edit prompt string | equal to `_get_edit_prompt`, for the bare instruction and the `{"edit_instruction": ...}` form |
| Token ids with the vision pads expanded | equal (length and sha256 of the int64 ids), 12 cases |
| Vision token count and vision copy size | equal |
| Matte: PIL luma then Lanczos to the source size | byte-equal to Pillow |
| Cover-crop, before the fix (engine: bicubic; diffusers: PIL Lanczos with ceil-sized scale) | differed: mean 4.2 to 6.9 levels (max 27 to 47, 76 to 81 % of pixels above 1 level) on the high-frequency test picture, every case but the 1024x1024 one |
| Vision copy, before the fix | differed: mean 0.5 to 6.4 levels, up to 42 |
| **Cover-crop and vision copy with `pilResampling` (the RMBG 3.0 path since #1529)** | **byte-equal to the reference on all 12 crops.** Vision copies byte-equal except the two whose thumbnail is not on the 32-pixel grid (777x555, 1920x1080): there the processor resizes again, transformers 5.25 does that with torchvision's uint8 bicubic, and the engine's PIL bicubic differs by at most 1 level on about 0.1 % of pixels (mean 0.002) |

Two PIL details the fix needed, both now in `Resample`: `BicubicPil8` (PIL's fixed-point BICUBIC, for `thumbnail` and the grid resize) and Pillow's pass order. Pillow (`Resample.c`, `ImagingResampleInner`) runs the vertical pass first when the height
shrinks by more than twice what the width does; the 8-bit rounding between the passes makes that visible (1000x3000 to 592x1776 differed by up to 21 levels until `LanczosPil8` followed it). `PilThumbnailSize` reproduces `Image.thumbnail`'s size rule; its
`reducing_gap` pre-shrink never applies to a trained-size crop except at extreme aspect ratios (a side over 1,536 pixels with a 768 limit at 1:20 or more), which is not handled.

The test picture is a worst case for resampling filters; a photograph differs less. How much a crop difference moves the matte is not measured: that needs the GPU run.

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

**Timing (not like for like).** Reference, 3060, sequential offload: 189 s for the pipeline (first step 145 s including warm-up, then about 14 s per step), 2,376 MiB peak allocated. Engine in-pipeline time after the encoders are released, warm: int8 47 s, bf16 72 s; the bf16 run again logged the engine's warning that the process went past the video memory Windows gives it (589 of 783 tensors resident). `nvidia-smi` peaks 11,313 MiB (int8) and 11,967 MiB (bf16). Speed against Python is not shown: the reference had to offload, so a like-for-like comparison needs a card that holds bf16 (the 4090).

**Not measured:** other photos or aspect ratios, the 4090, a float32 engine encode, the original gated weights, ComfyUI.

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

## Found and fixed: the engine's decoded background sat about 0.014 above black

On every photo the engine's decoded picture (stage `decoded`) was about +0.0136 above diffusers' in the black background (mean -0.9859 against -1.0003, 1.7 of 255 levels), so the engine matte had alpha above 0 on about 76 % of the pixels where the reference has 12 %, and 7.9 % more total alpha: a cutout composited over a colour was faintly translucent.

**Cause.** The engine decodes the VAE in one pass when the memory free after a pool trim covers the worst convolution workspace plus 1.5 GB, and in 64-latent tiles otherwise (`VaeDecoder.DecodeTiled`). On a 12 GB card the VRAM policy keeps the 7.5 GB denoiser resident through the decode, leaves about 2.1 GB, so the decode was tiled ("VAE tiled decode ... 2x3 tiles" in the log). A tiled decode is not the one-pass decode: GroupNorm and the mid-block attention see a tile, not the picture. diffusers decodes the whole picture. It also explains why the same decoder run alone on an idle card matched diffusers to RMS 0.0006 (it took the one-pass path), and why the tile size changed the result (tile 32: mean +0.020, RMS 0.042).

**Fix.** `VaeDecoder.FullResolutionBlockedByMemory` reports that a one-pass decode is allowed but short of memory; `Fibo2Pipeline.GenerateEdit(exactDecode: true)`, which the RMBG 3.0 variant sets, then frees the denoiser (`Release(force: true)`) before decoding. The cost is that the next generation uploads the denoiser again. Other Fibo 2.0 edits and generations keep the old behaviour (tiled on a full card).

**Result (int8 build, photo 084362, same noise).** Decoded background mean -1.00084 (diffusers float32 -1.0003); matte alpha above 0 on 11.4 % of pixels (reference 11.7 %, was 76 %); matte mean absolute difference to the reference 0.062 levels (was 1.71), Pearson 0.99988, IoU at 128 0.9991, 0.08 % of pixels more than 8 levels apart. The log shows the denoiser freed before the decode. Also re-run with the fix: bf16 build on photo 032887 (matte mean difference 0.046 levels, was 1.67; Pearson 0.99997; alpha nonzero on 9.2 %, reference 9.2 %) and int8 on 065350 (mean 0.125, was 0.61; Pearson 0.99997; 16.1 % against 16.1 %). The one-pass decode itself is faster than the tiled one (about 2 to 3 s against 3.4 to 4.7 s warm on this card). **Cost of freeing the denoiser** (`Rmbg3ConsecutiveCutoutsGpuTests`, three cutouts in one process, int8 build, 3060, photo 084362, Debug test build, 2026-12-03): before the fix (denoiser kept resident, tiled decode) the second and third cutouts took 34.5 and 34.3 s; with the fix (denoiser freed before each one-pass decode, uploaded again for the next cutout) 32.1 and 32.0 s. So consecutive cutouts are not slower: the upload is hidden by the faster one-pass decode (about 2 to 3 s against 3.4 to 4.7 s) and the page-cached host copy; the upload alone was not separated. The first cutouts (109 s before, 37 s after) differ by a cold file cache and are not comparable. Not re-run with the fix: photo 054931.

**Ruled out on the way** (so nobody repeats them): the latent (diffusers' float32 decode of the engine's final latent is at -1.0003), bf16, the unnormalisation (the engine's `vae_latent` equals a numpy unnormalisation exactly), the convolution route and TF32 (`numerics.convCudnn=false`, `numerics.noTf32=true` and `numerics.sdpaNoTf32=true` leave the offset unchanged), a VAE encode beforehand, and a second decode in the same process (identical).

**Pinned by** `Fibo2VaeBlackLevelGpuTests.OnePassDecode_AfterTheBallastIsFreed_MatchesDiffusersFloat32` (GPU, gated on `HARTSY_FLUX2_VAE` and `RMBG3_VAE_PROBE`): with a ballast weight taking all but 2 GB of the card the decoder reports the one-pass decode blocked; with it freed the decode matches diffusers' float32 decode of the same latent within RMS 0.002 and a background mean offset under 0.002 (measured 0.00058 and 0.00052).

## The matte of a hard photo depends on the noise, in diffusers and in the engine alike (2026-12-03)

Photo 084362 (a child behind a striped sofa and a cat) comes out in two modes. On the same photo, with the int8 engine build: the engine's own seed-0 noise gives a matte covering 39.0 % of the pixels (the child, the sofa cushions and the cat); noise from numpy seeds 11 to 14 gives 36.9 %, 13.2 %, 37.0 % and 11.2 %; the saved torch seed-1 noise gives 10.8 % (the child). diffusers with torch seeds 0, 1 and 2 gives 10.8 %, 10.8 % and 11.1 %, and **with the numpy seed-11 noise gives 36.9 %**: the reference flips to the large mode on exactly the noise that flips the engine, and the two mattes agree there (Pearson 0.999993, mean difference 0.24 levels, IoU at 128 0.9999). So the two modes are the model's own, and the engine follows diffusers in both; what differs between the frameworks is only which noise a seed draws (the engine's seed-0 noise is not torch's seed-0 noise). The consequence for a user: an RMBG 3.0 cutout of an ambiguous photo can include or drop a large object depending on the seed, and which mode a seed lands in is a property of the noise it draws, not of the seed. The two sections above describe the engine's old numpy-based seed-0 noise; the next section replaces it (the card's seed-0 recipe draws on the GPU, and that noise is not torch's CPU seed-0 noise either).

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
