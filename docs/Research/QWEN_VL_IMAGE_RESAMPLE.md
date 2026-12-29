# Qwen-VL preprocessing and decode comparisons

Use `BicubicPil8` to reproduce PIL on bytes. Hugging Face `Qwen2VLImageProcessor` defaults to
`resample: 3` (transformers 5.6.2 and 4.46.3). The engine's processor class still defaults to bilinear.
Check the caller before switching filters.

- `Qwen3VlChatModel` reads the checkpoint choice with bicubic fallback. `Qwen35VisionTower` uses PIL bicubic.
- An image already on the patch grid bypasses filtering. A 1280×720 input can become 1280×736
  even when it fits the pixel budget.
- Dexter uses antialiased bilinear on floats. LongCat-Image and Qwen-Image follow ComfyUI's plain
  bilinear `process_qwen2vl_images` through `Qwen25VlImageProcessor`.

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

## Not measured here

- GPU runs: the resize runs on the CPU in every backend, and the tower is unchanged.
- Other Qwen-VL checkpoints than Qwen3.5-4B's tower weights.

## Comparing decode

Force the **same token** after prefill. The rank-3 LoRA INT8 test's CPU and RTX 3060 argmaxes were
125 and 434 despite prefill relRMS 0.010. Decoding separately gave 1.35. At `a61cb471c`,
`Cuda_DecodeWithAdapterOnAllProjections_AgreesWithTheCpuForOneForcedToken` measured 0.0115
when forced (limit 0.03, with and without preload). Removing K or V for the entire run gave 0.069
or 0.20. This does not isolate decode-only loss. The real 8B magic-prompt run on 2026-12-15
demonstrated captioning, without numerical comparison.
