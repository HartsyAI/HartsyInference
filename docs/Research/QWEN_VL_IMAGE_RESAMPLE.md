# Qwen-VL image resize: what the engine did, what upstream does, and what changed

`Qwen3VlImageProcessor` smart-resizes a picture to the size the vision tower reads, normalises it and cuts it into patches. Until this change it
always resized with a plain half-pixel bilinear on the float picture. The Hugging Face `Qwen2VLImageProcessor` that every Qwen2-VL, Qwen3-VL and
Qwen3.5 checkpoint names in its `preprocessor_config.json` resizes with PIL **bicubic** (`resample: 3`), also when the file says nothing: that is the
class default (transformers 5.6.2 `models/qwen2_vl/image_processing_qwen2_vl.py:94`, `resample = PILImageResampling.BICUBIC`; 4.46.3 the same file,
line 168). The processor now has a `VisionResample` choice: `Bilinear` (the old behaviour, still the default of the class), `BilinearAntialias`
(torch's `F.interpolate(mode="bilinear", antialias=True)`, what Dexter-1's own code does) and `BicubicPil8` (PIL bicubic on the 8-bit picture).

## Measured, against transformers itself

Real Qwen3.5-4B vision tower (`model.visual.*`, F32, CPU), transformers 5.6.2 `Qwen2VLImageProcessor` (fast, torchvision, and slow, PIL) and
`Qwen3_5VisionModel` unchanged (`tools/parity/dump_qwen_vl_processor_reference.py`, Docker, offline), the engine through
`QwenVlResampleRealWeightsTests` (2026-12-16/17). Seeded pictures with 9 to 40 px text, pixel budget = `size.longest_edge`. Metric: relative L2,
`||engine - upstream|| / ||upstream||`, on the pixel values and on the tower's merged rows. The engine tower over Hugging Face's own pixel values
(the baseline) is 1.4e-5 to 8.7e-5, so a difference larger than that comes from the resize.

| Picture, budget (shrink) | filter | pixels vs HF slow (PIL) | tower rows vs HF slow | tower rows vs HF fast |
|---|---|---|---|---|
| 4000x3000, 262144 px (6.9x) | Bilinear (old) | 0.287 | 0.796 | 0.795 |
| | BilinearAntialias | 0.032 | 0.273 | 0.273 |
| | BicubicPil8 | 0 (bit-equal) | 8.5e-6 | 1.3e-2 |
| 1920x1080, 518400 px (2x) | Bilinear (old) | 0.101 | 0.673 | 0.674 |
| | BilinearAntialias | 0.048 | 0.476 | 0.476 |
| | BicubicPil8 | 0 (bit-equal) | 7.6e-5 | 2.1e-2 |
| 2400x1800 page, 1048576 px (2x) | Bilinear (old) | 0.0135 | 0.185 | 0.186 |
| | BilinearAntialias | 0.0168 | 0.149 | 0.150 |
| | BicubicPil8 | 0 (bit-equal) | 2.6e-5 | 2.5e-2 |
| 1280x720, 16.7M px (no shrink, 720 to 736) | Bilinear (old) | 0.027 | 0.247 | 0.245 |
| | BilinearAntialias | 0.029 | 0.238 | 0.236 |
| | BicubicPil8 | 0 (bit-equal) | 3.4e-5 | 1.2e-2 |

Hugging Face's two classes differ from each other by 4e-4 to 7e-4 in the pixels (torchvision's bicubic is not PIL's, off by one 8-bit level at most)
and 1.2e-2 to 2.5e-2 in the tower rows. `BicubicPil8` is bit-equal to the PIL class, so the engine follows that one; whichever class a user's
Python picks, the tower rows are 7 to 60 times closer than before to the fast class and thousands of times closer to the PIL one.

## Why a picture that needs no shrink still differed

The 1280x720 row has a budget above its size, so nothing is shrunk. The tower still reads a grid of 32 px units, so smart-resize takes 720 to 736
and the picture is stretched by 2 %. Every picture whose sides are not already multiples of 32 is resampled, and the old half-pixel bilinear
samples four pixels where PIL's bicubic weighs sixteen; at text edges that is already a 0.03 difference in the pixels and 0.25 in the tower rows.
The old default hurt every picture that was not already on the grid, not only large ones. Pictures that arrive on the grid are untouched by every
filter (tested), which is why Qwen4, Fibo2 and the MOSS-Image and Flux.3 upsampler paths do not change.

## Cost

CPU, the fastest of three `Preprocess` calls on a 4000x3000 picture, budget 262144 px (2026-12-16, this PC, no GPU): Bilinear 10 ms (it skips
pixels when it shrinks, which is the fault), BilinearAntialias 216 ms, BicubicPil8 455 ms. On the 2400x1800 page at 1048576 px: 75, 90 and 224 ms.
It runs once per picture, before a tower pass that takes seconds on the same CPU, so the cost is a once-per-image 0.45 s at most.

## Greedy answers on the invoice page

`tools/parity/run_qwen_vl_generate_reference.py`: Qwen3.5-4B (bf16, `E:\Models\Qwen3.5-4B`), transformers 5.6.2 in `hartsy-ref:tf562`, CPU, greedy,
at most 100 new tokens. The picture is the 2400x1800 invoice page (decoded RGB sha256 `ad7dc92d…238`), `max_pixels` 1048576, grid 54x72, 972 image
tokens. Question: "Read this invoice. What are the invoice number, the date and the total due? Answer in one short sentence." (2026-12-18.)

| Pixels | Answer | Tokens |
|---|---|---|
| Hugging Face fast processor | "The invoice number is 48-7719, the date is 14 March 2026, and the total due is 848.83." | 42 |
| Hugging Face slow processor (PIL) | the same | 42 |
| Engine `BicubicPil8` | the same | 42 |
| Engine `Bilinear` (old) | the same | 42 |

The four token id sequences are identical. The check passes: `BicubicPil8` gives the Hugging Face answer. It does not separate the two filters:
`Bilinear` also gives the same answer on this picture, so the answer alone does not show the fault. The pixel and tower numbers from the same
`QwenVlResampleRealWeightsTests` run (CPU, relative L2) do:

- `Bilinear` against the fast processor's pixels: 1.35e-2, with 4.78 % of values off by more than two 8-bit levels. Tower rows against Hugging Face rows: 1.86e-1.
- `BicubicPil8` against the slow processor's pixels (PIL bicubic): exact, 0. Tower rows against Hugging Face rows: 2.6e-5.
- `BicubicPil8` against the fast processor's pixels: 5.9e-4 (the fast and slow Hugging Face processors differ by the same amount). Tower rows against the fast
  processor's rows: 2.5e-2, the tower amplifying a 5.9e-4 pixel difference; the tower on the fast pixels against the fast rows is 2.4e-5.

The pixel dumps were regenerated at this head and are byte-identical to the 2026-12-16 ones. The `Qwen3.5-4B` folder ships no `preprocessor_config.json`:
the processor is the `Qwen2VLImageProcessorFast` config of `Qwen3-VL-4B-Instruct` (no `resample` key, so Hugging Face's class default, bicubic), with the
size set by the script.

## Not measured here

- GPU runs: the resize runs on the CPU in every backend, and the tower is unchanged.
- Other Qwen-VL checkpoints than Qwen3.5-4B's tower weights.

## Per caller

Which processor the upstream of each caller uses, and what the engine does now. Lines are on the head of this change.

| Caller | Upstream processor and `resample` | Engine before | Engine now |
|---|---|---|---|
| `Qwen3VlChatModel` (`Qwen3VlChatModel.cs:139`, used by the Duo intent model) | `Qwen2VLImageProcessor(Fast)` of the checkpoint folder; reads `resample` from its `preprocessor_config.json`, 3 when absent | Bilinear | `resample` from the file (`VisionResampleNames`), bicubic when absent; any other value is refused by number |
| `Qwen35VisionTower.Processor` (`Qwen35VisionTower.cs:36`) | Qwen3.5 checkpoints that ship a config say `resample: 3` (`SenseNova-Loop-9B`, `flux-3-image-klein-pup`); `Qwen3-VL-4B-Instruct` has none and takes the class default 3 | Bilinear | `BicubicPil8` |
| `Qwen35TextEncoder` (MOSS-Image), `Flux3PromptUpsampler` (`Flux3PromptUpsampler.cs:238`), `Qwen4VisionTower` | same Qwen3.5 tower | the callers size the picture to the vision grid first (`VisionInputSize`, `ReferenceSize`, "the caller resizes first"), so no filter runs | unchanged (tested: a picture already on the grid is identical for every filter) |
| `Fibo2EditSupport` (`Fibo2EditSupport.cs:68`) | ComfyUI `TextEncodeFibo2` (thumbnail, then bicubic to the vision grid, `Fibo2EditImages.cs:73`) | the pictures reach the processor on the grid | unchanged, same test |
| `MiniMaxH3TextEncoder` (`MiniMaxH3TextEncoder.cs:176, 401`) | not checked here (another session's model) | Bilinear | unchanged; the table above is for the Qwen3.5 tower, not H3's |
| `Qwen4` | its own processor | grid-prepared | unchanged |
| `DexterModel` (`DexterModel.cs:90`) | Dexter's own `prefix.py:118-136`: `F.interpolate(bilinear, align_corners=False, antialias=True)` on the float picture, no 8-bit rounding | `BilinearAntialias` | checked against it, unchanged |
| `Qwen25VlImageProcessor` (LongCat-Image, Qwen-Image: `LongCatImageRecipe.cs:173`, `QwenImageRecipe.cs:283`) | ComfyUI `process_qwen2vl_images` is the reference: plain bilinear | Bilinear | unchanged on purpose; numbers below |

## Left as it is: `Qwen25VlImageProcessor`

It mirrors ComfyUI's `process_qwen2vl_images` (plain bilinear) on purpose, because LongCat-Image and Qwen-Image are checked against ComfyUI. Against
transformers 5.6.2's own `Qwen2VLImageProcessor` (Qwen2.5-VL-7B-Instruct `preprocessor_config.json`: `min_pixels`/`max_pixels` keys, `resample` 3)
on the 2400x1800 page at 1048576 px (grid 62x84 patches of 14 px), pixel values rel L2 1.2e-2 (max 0.38) against both the fast and the slow class
(`Qwen25VlProcessorRealPictureTests`, `tools/parity/dump_qwen25_processor_reference.py`, CPU, 2026-12-17). Pixels only; the Qwen2.5-VL tower was
not run, so how far this moves a model's answer is not measured. Qwen4 and MiniMax-H3 were not measured; their default stays `Bilinear`.
