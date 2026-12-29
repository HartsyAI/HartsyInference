# CoLa3D geometry decoder

`CoLa3DGeometryDecoderKeyMapTests` compares `Models/CoLa3D/geometry_decoder.pt` with the
pretrained TRELLIS.2 decoder. Matching keys allow reuse, but substituting weights changes geometry.

## Top-level key groups

292 tensors, 474,231,463 elements. Block indices are shown as `#`; `blocks.{s}` is the stage, and the block index inside
a stage runs from 0 to the stage's block count.

| Key group | Tensors | Shapes (per stage where they differ) |
|---|---|---|
| `from_latent.{weight,bias}` | 2 | `[1024, 32]`, `[1024]` |
| `blocks.{s}.{n}` `SparseConvNeXtBlock3d` | 4 + 16 + 8 + 4 blocks | `conv.weight` `[C, 3, 3, 3, C]`, `conv.bias` `[C]`, `norm.{weight,bias}` `[C]`, `mlp.0` `[4C, C]`, `mlp.2` `[C, 4C]`, `to_subdiv` `[8, C]`; C = 1024, 512, 256, 128 |
| `blocks.{s}.{n}` `SparseResBlockC2S3d` (one per stage) | 4 | `norm1` `[C]`, `conv1` `[8C/2, 3, 3, 3, C]`, `conv2` `[C/2, 3, 3, 3, C/2]`, `to_subdiv` `[8, C]`; C = 1024, 512, 256, 128 |
| `output_layer.{weight,bias}` | 2 | `[7, 64]`, `[7]` |

Stage 4 (64 channels) has no blocks in this checkpoint, matching `num_blocks = [4, 16, 8, 4, 0]`.

## Relation to the shape VAE decoder

- All 292 keys and shapes equal `ShapeVaeKeyMap.Decoder(ShapeVaeConfig.NextDcF16C32.Decoder)`, the existing shape-VAE
  decoder map. No new key map is needed.
- All 292 values differ from `TRELLIS2-ShapeVAE/shape_dec_next_dc_f16c32_fp16.safetensors` (max absolute difference
  0.0270593, at `blocks.1.16.to_subdiv.weight`). CoLa3D finetuned the decoder, so the two are different weight sets.
- The reference demo (`scripts/inference/demo.py`) passes `geometry_decoder.pt` as `--geo-ckpt`. The alternative is
  `--pretrained-geo`, which loads the pretrained shape-VAE safetensors.

## Open comparisons

`CoLa3DCheckpointConverter` selects the pretrained file. Before changing the default, compare fixed
latents with Python's `DecomposableVaeDecoder`. The 12-voxel shape VAE check excludes the fine-tuned
weights. Measure CPU cost at real 1024-grid occupancy. F32 weights alone take about 1.9 GB.

For prompts, verify the training camera, framing, mask size and resize policy. The engine reads full-size
red coverage, ignores alpha and allocates by area × query count. Point prompts snap to the nearest
occupied voxel by L1 distance, first row on ties. No upstream prompt comparison establishes those choices.
