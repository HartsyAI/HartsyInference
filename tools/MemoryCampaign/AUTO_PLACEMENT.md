# Auto placement limits

Read [client controls](../../docs/MULTI_GPU.md) for configuration. The [memory campaign](README.md) measured admission,
[CPU](VERIFICATION.md) and [GPU](CUDA.md) behavior across revisions starting at `639a1ceb6`.
A lower bound can rule out a job. Passing it still leaves unprofiled work unknown.
A plan cannot enforce driver allocation limits, reserve resident mapped pages or control other processes.

## Qwen regression

A [representative Qwen3.6-35B-A3B UD-Q4_K_XL header](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c)
declares `qwen35moe`, 40 blocks, 256 experts and top 8. The old 2.5× estimate turned 20.8 GiB into 52.1 GiB.
The original file was unidentified. `HybridMemoryTests` reconstructed 733 descriptors with synthetic 11 GiB GPU and
36.4 GiB RAM. The CPU expands quantized projections. Packed backends retain supported blocks.
A synthetic 9,000-token CUDA prompt reserved 9,216 rows. F16 saved 288 MiB per KV copy. Dense Qwen outputs
cannot validate the full mixed-quant MoE. [Fixture assumptions and upstream comparisons](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/AUTO_PLACEMENT.md#L5-L21).

## Preview and model replacement

- Use checkpoint headers, actual prompts (including tools and image tokens) and live capacity. GGUF shard header
  digests protect cached metadata. On Windows, use the smaller available NVML physical and CUDA budget readings.
- An idle profiled CPU transformer may offer `ReplaceableHostBytes` for owned F32 storage. Count tied weights once.
  Exclude mappings, leased slots, offloaded experts and schedulers. On single CUDA, count the idle backend's weights.
  Release the slot, then replan from live readings. Keep its lock across timeouts and reuses.
- CPU Llama, Qwen2/3 and Granite MoE GGUF can omit combined projections under pressure. Keep widening and KV scratch.
  For CUDA, check conversion room on each participant including the logits stage. A warm forecast covers growth.
- `ITextService.ReleaseIdleModels` rechecks free RAM after each release. Unknown capacity ends the sweep.
  Preserve requested paths, active, deploying, scheduled and leased models, explicit keep policies and busy devices.
- An allowlist can still permit primary selection with multi-GPU off. Honor pinned primaries, explicit splits and
  fallback restrictions. [Detailed replacement cases](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/AUTO_PLACEMENT.md#L23-L45).

## Executor and coverage limits

These are the December 2026 campaign boundaries. Check the [original matrix](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/AUTO_PLACEMENT.md#L47-L92) for
per-model accounting and [test evidence](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/AUTO_PLACEMENT.md#L94-L142) for the exact builds, failures and retries.

| Route | Covered | Limits |
|---|---|---|
| Qwen35, SenseNova and Nanbeige | Recurrent storage and repeat visits separated from shared weights | Full-size pressure and GPU behavior, no recurrent split |
| Llama, Qwen2/3, Granite MoE | CPU projection choices and selected CUDA splits or offload | Additional layouts, attached projectors, sustained traffic, peer scoring |
| Qwen4, MOSS-VL | Per-layer CUDA estimates or CPU text minimum | Image tower, live video, storage traces, multi-GPU measurements |
| Directory loaders | Selected Hy4, Ling, GLM and Maxwell components | See [architecture evidence](ARCHITECTURES.md) for full replies vs isolated tokens |
| Image and video | Per-device recipe phases, selected Wan, PixVid, AuraFlow, FastFrames and Ming-Image lifetimes | Generic activation estimates, overlap, mixed placements, full job peaks |
| Restore, vision and embeddings | SeedVR2, SAM 3, BiRefNet and DINO minima or selected executions | Full restoration, masks, auxiliary encoders, GPU and embedded uses |
| Decision | Clef-2 header, policy and tiny retention checks | Full live traffic and hard peak limits |
| Mesh | Hunyuan3D Part, shape and Idol CPU components | GPU, high resolution and full peaks |
| Speech and ASR | Piper, Kyutai and Whisper header or reuse checks | Waveform, alignment, workspace and streaming costs |
| Other audio | Fish Thinker router, Magenta open and frames, MusicGen and DeFormer minima | Sustained streams, late style assets, whole requests and device workspaces |
