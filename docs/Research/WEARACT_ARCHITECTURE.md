# WearAct offline block sampling

The [driver](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/inference/pipeline_wan.py#L679-L805)
edits a source clip using garment images. The engine has an internal
[block schedule](../../src/HartsyInference.Diffusion/Schedulers/WearActBlock.cs) for F32 host tensors.
It does not load a WearAct checkpoint or expose garment editing. Keep the
[original release](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p/tree/d2548274eb0c05e4fd96fc7572f617a56b3de994)
out of packages. Check the applicable license and permissions before acquiring, converting or distributing any assets.

## Frame mapping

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
- Supply independent initial and intermediate noise streams across the clip, seeded with the requested seed
  and seed plus one respectively. Apply [fresh noise](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/blob/a66095ecdbc322cd8526295cbc9ad4a220c0ad63/demo/third_party/wan_src/utils/scheduler.py#L14-L43)
  only between steps. Commit the last clean result once per block without the source tokens.

## Remaining checks

Inspect the real garment and source conditioning, cache retention, backbone, precision and VAE behavior
before exposing a recipe. Verify through motion, occlusions and clip boundaries against approved upstream
examples. Synthetic velocities and frame indices cannot establish output quality.
