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
ranges establish storage layout only. [CPU evidence](../Checklists/Parity/Video.md#magi-2-w4a8-expert-decode) covers the layer 2 feed-forward branch.

Single-file inventories from the same revision (bytes and SHA-256 from HF LFS metadata):

- magi2_w4a8_int.safetensors 274977049816 `da912b3ceae85f69dbb1f2897d39e1770710ed9ee41a944ba807a184dfe97815`
- qwen3.5_27b_w4a8_int.safetensors 18253926187 `418b9f9d3cf36605cb4c2b25449d2e8dc68c3f8ea404d7acbf0622a75dd9c9cb`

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
length through SwarmUI before comparing CLI and API output. No generation or weight parity claim yet.
