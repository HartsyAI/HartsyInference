# MAGI-2 audio and video

Snapshot 2026-12-29. This covers the 482B release, excluding the separate 114B Preview.
[Upstream](https://github.com/SandAI-org/MAGI-2/tree/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c)
requires a [separate commercial agreement](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE)
even for evaluation by a for-profit organization. Check authorization before downloading or running weights.
Keep weights out of the package. Review distribution obligations before releasing any derived materials.

## Expert storage

The [release config](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/configs/magi2.json)
overrides the generic split width with 8192. Dividing the residual width (6144) by 16 would give wrong offsets.
Layers 2 through 37 each have 16 routing heads with 256 experts per head. The first axis is
`head * 256 + localExpert`. Each head selects eight experts by biased sigmoid scores, then normalizes
the original scores over the selected set and scales by 5.16.
The reference uses max(sum, 1e-12) as the denominator. The shared MoeRouteArgs.RenormEpsilon
is additive. Test near-zero and saturated scores separately before reusing that path.

The [official index](https://huggingface.co/sand-ai/MAGI-2/blob/b2622a9d6c127c66ca73d28a73fdd7050f9e171c/model.safetensors.index.json)
uses `block.layers.{layer}.mlp.moe_mlp.`. From the
[model](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py),
expect BF16 W_gate_up [4096,4096,512] (gate before up) and W_down [4096,512,2048].
One BF16 expert pair takes 6 MiB. A layer can touch all 4096 experts across a clip, so batch routes
by expert and bound staging independently of token count. Use 64-bit offsets throughout.

The [community W4A8 index](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/098d548a3ddcf06e2c4fa88df053d32ccf7730b2/w4a8_sharded/model.safetensors.index.json)
adds .weight, .weight_s_channel, .weight_s_rel, .weight_codebook and .comfy_quant per matrix.
The single-file transformer header (293160 bytes) has 36 banks of each shape. For each projection
the stored shapes below start with 4096 slots. A slot is a complete matrix for one expert.

| Projection | I8 packed matrix | F8_E4M3 relative scales | F32 row scales |
| --- | --- | --- | --- |
| Gate and up | 4096 × 256 | 4096 × 32 | 4096 |
| Down | 512 × 1024 | 512 × 128 | 512 |

Each projection shares a 16-entry F32 codebook across its slots. Both layer 2 descriptors specify
`asym_w4a8_int8`, group_size 16, convrot_groupsize 256 and num_experts 4096. They omit the
convrot flag, which the generic Comfy reader requires for rotation. Keep that interpretation local.
The [community decoder](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/1c3e9d2c3246bc332a4f85fb1e9d73ad475780c8/backend/w4a8_ops.py)
has a rotated fast path. Compare the engine's dense BF16 reference with the unrotated dequantization
path, or apply the same rotation to the inputs before comparing projections. The header and descriptor
ranges establish storage layout only. [CPU evidence](../Checklists/Parity/Video.md#magi-2-w4a8-expert-decode) records checkpoint comparisons.

Single-file inventories from the same revision (bytes and SHA-256 from HF LFS metadata):

- magi2_w4a8_int.safetensors 274977049816 `da912b3ceae85f69dbb1f2897d39e1770710ed9ee41a944ba807a184dfe97815`
- qwen3.5_27b_w4a8_int.safetensors 18253926187 `418b9f9d3cf36605cb4c2b25449d2e8dc68c3f8ea404d7acbf0622a75dd9c9cb`

## Transformer boundary

Magi2Transformer consumes compact text features, latent rows, four-axis coordinates, modality labels
and time features. It returns audio and video predictions in original row order. Text padding is
excluded before attention. The time features replace the first 64 channels after input projection.

- The four outer blocks (0, 1, 38, 39) use per-modality attention, residual projections and dense MLPs.
  Interior attention and residual projections are shared. The interior MLP still normalizes by modality.
- The RoPE table uses 6144 / 64 = 96 channels. Rotate two halves of 48, leaving 32 of each head's
  128 channels alone. Attention uses 64 query heads and eight KV heads. The BF16 result takes
  the sink probability adjustment before the learned output gate.
- The shared hyper-connection mixer ends Sinkhorn on columns. Complete the final row normalization
  and transpose to the mixer's source-first layout before spreading the branch back to four streams.

## Expert placement

Magi2Residency belongs to one checkpoint and a single serial forward at a time. Pass it to the
transformer across denoising steps. The shared offload registry keys each routing head by
`layer * 16 + head` and each local expert by its original id. ExpertScheduler pins device hits.
HostExpertCache fills only complete 6 MiB BF16 experts within the supplied byte budget.
ExpertBank keeps stable tensor identities, so replacing a host entry would retain the old
allocation. Only host-resident experts are eligible for MoeExpertOffload admission and eviction.
Remaining misses use bounded shard reads on the host. A separate 4 MiB allowance enables
one decoded projection ahead. Those budgets exclude activations and codec scratch.
Keep the MAGI gate on both paths because the regular packed host runner does not implement
the shifted linear term and the 1.702 sigmoid slope.

## Experimental joint generation

For local noncommercial text-to-video tests, call `engine.Video.GenerateMagi2Async` on a CUDA
engine with a `Magi2Request`. Supply local paths to the W4A8 transformer, a Qwen3.5-27B GGUF,
Wan2.2_VAE.pth, ear_vae_44k.pyt and audio_latent_stats.safetensors. Width and height are
multiples of 16. Duration rounds up to a complete group of Wan frames plus the repeated tail at
25 fps. The request defaults to 16 steps. The usual `VideoGenerationResult` carries both media
streams. See [the integration tests](../../tests/HartsyInference.Engine.Tests/Parity/Magi2GenerationTests.cs)
and [measured limits](../Checklists/Parity/Video.md#magi-2-joint-sampling).

The encoder releases its weights before the CUDA transformer runs. Expert caches are released
before the streaming Wan 2.2 decoder runs on CUDA with the shared VAE precision setting.
Wan stages temporal history in RAM and consumes it without replacement on the final group.
Attention splits long queries into batches of up to 4,096 rows over the full key and value tensors.
The CPU handles scheduling, packed weight decode and EAR audio. With no expert caches the transformer
streams expert projections to CUDA. With RAM and VRAM caches, each routing head fills
available slots in descending order of routed rows, subject to the shared per-layer cap.
When the busiest eligible expert reaches the streaming threshold, the shared admission
policy uploads its selection before the head runs. Cold experts stream to CUDA at the same threshold. Smaller misses and host-only
residents run on CPU. With RAM alone, all expert computation stays on CPU. Set `MemoryPolicy.ExpertCacheRam` and
`ExpertCacheVram` for decoded BF16 experts. Both default to zero. A GPU slot needs a matching
RAM slot. For example 12 MiB RAM and 6 MiB VRAM hold two host experts and one device expert.
Reused experts can hit CUDA on subsequent passes. Set `Prefetch` to `off` to disable speculative
admissions and the extra projection read. These settings bound the expert caches only.

The engine entry point takes explicit files. Catalog discovery, CLI, HTTP, SwarmUI, reference
conditioning, 12.5 fps and Turbo-VAED remain outside this path.

## Integration and evidence needed

Use the engine video planner for ordered image, video and audio groups and first-frame conditioning.
Preserve Qwen3.5-27B layer 61 prompt features, Wan 2.2 latents, audio latent stats and independent noise
streams. Compare these inputs first, then attention sinks, four-stream residual mixing, routing IDs and
weights, one layer, the denoiser and both decoded streams. Compare against the same precision before
measuring quantization loss. Report disk bytes, cache misses, working set, VRAM and step time.

The [pipeline](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/pipeline/pipeline.py)
uses 16 steps without CFG, shifts 7 (video) and 3 (audio), 540p or 720p, Turbo-VAED or Wan decoding
and stereo 44.1 kHz ear-VAE. At 25 fps duplicate the last decoded frame once. At 12.5 fps keep the
decoded frame count. Ten seconds gives 249+1 or 125 frames respectively. Check timestamps and audio
length through SwarmUI before comparing CLI and API output. Full-resolution quality remains unverified.
