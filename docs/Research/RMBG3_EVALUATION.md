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
| **Cover-crop and vision copy with `pilResampling` (the RMBG 3.0 path since PR for this change)** | **byte-equal to the reference on all 12 crops.** Vision copies byte-equal except the two whose thumbnail is not on the 32-pixel grid (777x555, 1920x1080): there the processor resizes again, transformers 5.25 does that with torchvision's uint8 bicubic, and the engine's PIL bicubic differs by at most 1 level on about 0.1 % of pixels (mean 0.002) |

Two PIL details the fix needed, both now in `Resample`: `BicubicPil8` (PIL's fixed-point BICUBIC, for `thumbnail` and the grid resize) and Pillow's pass order. Pillow (`Resample.c`, `ImagingResampleInner`) runs the vertical pass first when the height
shrinks by more than twice what the width does; the 8-bit rounding between the passes makes that visible (1000x3000 to 592x1776 differed by up to 21 levels until `LanczosPil8` followed it). `PilThumbnailSize` reproduces `Image.thumbnail`'s size rule; its
`reducing_gap` pre-shrink never applies to a trained-size crop except at extreme aspect ratios (a side over 1,536 pixels with a 768 limit at 1:20 or more), which is not handled.

The test picture is a worst case for resampling filters; a photograph differs less. How much a crop difference moves the matte is not measured: that needs the GPU run.
