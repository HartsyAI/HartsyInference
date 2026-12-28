# WearAct offline block sampling

The [driver](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/inference/pipeline_wan.py#L679-L805)
edits a source clip using garment images. [WearActService](../../src/HartsyInference.Engine/Services/WearActService.cs)
accepts a local copy of the original 480p checkpoint, a Wan 2.2 VAE and a Wan umT5-XXL safetensors encoder.
The [original release](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p/tree/d2548274eb0c05e4fd96fc7572f617a56b3de994)
is CC BY-NC-ND 4.0. Keep it out of packages and use the original checkpoint for local noncommercial research.

The engine verifies the exact original file hash, plans the target grid, and runs text encoding, VAE encoding,
denoising and VAE decoding with independent model lifetimes. The VAE reads and widens only the tensors for the
active half. The shared denoiser placement scope reserves space for the rolling attention cache and streams any
remaining blocks on supported GPUs. The existing whole-clip Wan encoder bounds admission by the product of padded source frames and
pixel area. Use shorter prefixes or smaller dimensions within the 480p grid when that buffer would be too large.
The output is silent RGB24 at the detected source frame rate.

## Frame mapping

[Reference preprocessing](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/inference/pipeline_wan.py)
uses Pillow bilinear with a fractional center crop for the driver and centered black padding for garment images.

[Preparation](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/inference/pipeline_wan.py#L542-L585)
rounds up the latent count after temporal compression. One image stays one latent.
For video, the first five RGB frames yield two latent frames. Each subsequent block takes eight RGB frames
and yields two more latents. Read the source indices from each block, repeating the final frame where needed.
Keep only the first OutputFrames decoded frames of each block. For nine input frames the second block reads
indices 5, 6, 7, 8, 8, 8, 8, 8 and emits four frames. RGB and latent indices are zero-based.

## Sampling contract

- Use the [released settings](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/demo/src/streamedit/configs/causal_cd_tokencat_infer.yaml).
  Prime the garment history once at time zero with one to eight references. Video starts after the actual
  reference count. Multiply CacheStart by spatial tokens per frame for the transformer offsets.
- Pass the source as a separate sequence of clean tokens at time zero. The engine uses channel-first
  F32 [1, 48, T, H, W] with the Wan 2.2 latent grid divisible by the spatial patch size of two.
- The [warped grid](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/inference/pipeline_wan.py#L472-L484)
  selects entries 0, 250, 500 and 750 of a 1,000-point shift-five schedule, then just 0 and 500
  on later blocks. These match the explicit indices in FlowMatchDmdScheduler. Only token time is truncated.
  The [wrapper](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/demo/third_party/wan_src/utils/wan_wrapper.py#L341-L372)
  uses the full shifted sigma in double precision for the clean estimate, rounding once to the latent dtype.
- Supply independent Torch-compatible initial and intermediate noise streams across the clip, seeded with the
  requested seed and seed plus one respectively. Draw in frame-major order and BF16-round before converting to
  the engine's channel-major F32 layout. Apply [fresh noise](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/demo/third_party/wan_src/utils/scheduler.py#L14-L43)
  only between steps. Commit the last clean result once per block without the source tokens.

## Remaining checks

Verify longer motion, occlusions and clip boundaries against approved upstream examples. Performance and visual
comparisons must identify input size, frame count, reference count and noise source. Synthetic velocities and
frame indices cannot establish output quality.
