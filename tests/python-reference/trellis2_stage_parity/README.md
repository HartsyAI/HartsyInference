# TRELLIS.2 stage parity

Capture one real GPU run, then replay identical inputs through upstream CPU F32 code.
Use a local TRELLIS.2 clone, Torch, NumPy and safetensors. Run from this folder.

| Stage | C# side | Upstream side |
|---|---|---|
| Structure decoder (`ss_dec`) | `SparseStructureDecoder` on a seeded `[1, 8, 16, 16, 16]` latent | `SparseStructureDecoder` |
| Shape decode (7 channels, per-level child logits) | `ShapeVaeDecoder` via the pipeline | `FlexiDualGridVaeDecoder` up to the head (`SparseUnetVaeDecoder.forward(return_subs=True)`) |
| Dual-grid mesher | `DualGridMesher` on the C# field | `o_voxel.convert.flexible_dual_grid_to_mesh` on the same field, and on the upstream field |
| Texture flow, one forward | `Trellis2TextureFlow.Forward` on the captured shape latent and conditioning, seeded noise, t = 500 | `SLatFlowModel` with `concat_cond` |
| Texture decode | `Trellis2TextureDecoderStage` | `SparseUnetVaeDecoder` with `guide_subs` from the upstream shape decode, `* 0.5 + 0.5` |

[CPU substitutes](shims/) implement sparse convolution, softmax attention and sorted-key mesh lookup.
`cumesh` is empty. Sparse convolution assumes kd along x on both sides, so axis order lacks independent validation.

## How to run

1. Capture (GPU, one process at a time; about 3 minutes at 512): `dotnet run -c Release --project csharp/Capture -- <models/3D/trellis2>
   <image.rgba> 512 csharp/Capture/bin/Release/net10.0/Ptx <capture dir> 12`. The image is raw RGBA, square. It writes `shape_decode.tns`,
   `mesh.tns`, `texture_flow.tns`, `texture_decode.tns` and `times.txt` (per-stage seconds).
2. Forward inputs and outputs (GPU, about a minute): `dotnet run -c Release --project csharp/Forward -- <models/3D/trellis2> <capture dir>
   <Ptx dir> <capture dir>/forward.tns cuda`.
3. Compare on the CPU:
   `python -I run_stage_parity.py <TRELLIS.2 clone> <models/3D/trellis2> <shape decoder path without extension> <capture dir>` and
   `python -I run_forward_parity.py <same four arguments> [--flow-only] [--bf16]`.

Readbacks can cause reuploads in the next stage. Treat capture times accordingly.
For 1024 and 1536 cascades cross-check `mesh.tns` resolution against the decoder grid.
See [3D status](../../../docs/Checklists/MODEL_STATUS_3D.md) for evidence.
