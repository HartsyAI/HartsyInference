# Mesh post-processing and PBR baking

Scope: the model-independent toolkit in `HartsyInference.ThreeD` (`Geometry/Ops`, `Geometry`, `Io`) that turns a raw triangle mesh
plus a sparse voxel attribute volume into a decimated, UV-unwrapped mesh with baked PBR textures and a GLB. It replaces the
standard path of `to_glb` in `microsoft/TRELLIS.2` `o-voxel/o_voxel/postprocess.py` (commit `75fbf018`), which needs CUDA-only
cumesh, nvdiffrast, flex_gemm and OpenCV. Nothing here depends on a model.

## Chain

`PbrMeshPostProcessor.Process`: weld and fill holes (snapshot into `TriangleBvh`) -> `MeshDecimator.DecimateStaged` (3x target,
clean, target, clean, unify orientation) -> `UvUnwrapper` -> `TextureBaker` -> `Inpainter` -> `PbrMaterial` -> `PbrGlbWriter`.
Every stage is a public type of its own and usable alone.

## Algorithms and upstream mapping

| Upstream | Here | Notes |
|---|---|---|
| cumesh `simplify` | `MeshDecimator`: Garland-Heckbert quadric edge collapse | Link condition keeps the mesh manifold and its genus; boundary edges get penalty planes and boundary vertices never move; a collapse that turns a neighbor face past `MinNormalDot` is refused. Deterministic: ties break on edge keys. |
| `remove_duplicate_faces`, `repair_non_manifold_edges`, `remove_small_connected_components`, `fill_holes`, `unify_face_orientations` | `MeshCleaner` | Non-manifold edges are repaired by splitting vertices, as upstream's docstring says ("duplicates with the same coordinates"): the consistently wound, largest pair of faces stays joined, the others are cut off along the edge with copies of its two vertices, and no face is removed (`RemoveNonManifoldFaces` is the variant that drops them). Components are vertex-connected and judged by area ratio. Holes fill as a triangle or a centroid fan. Orientation floods across manifold edges, then flips closed components with negative signed volume (extra). |
| cumesh `uv_unwrap` | `UvUnwrapper` | Charts grow face by face (`UvChartGrower`): a face joins when its normal is within the cone of the chart's projection normal and its projected triangle overlaps nothing in the chart, so a chart is valid by construction. Small charts dissolve into large neighbours at a wider cone. Planar projection per chart (mean normal when that stays valid), MaxRects (up to 256 charts) or a bottom-left skyline at uniform texel density, with a gutter that never drops below `MinPaddingTexels`. |
| cuBVH `unsigned_distance` | `TriangleBvh` | Median-split BVH, exact closest point and barycentrics, thread-safe queries. |
| nvdiffrast UV rasterize | `Rasterizer` | CPU, banded over rows, lowest triangle index wins on overlap, so threading never changes the result. |
| flex_gemm `grid_sample_3d(trilinear)` | `SparseAttributeSampler` | See conventions. |
| cv2 `inpaint(INPAINT_TELEA)` | `Inpainter` | Telea fast marching with gradient-corrected weights on float data. |
| trimesh GLB export | `PbrGlbWriter` | Embedded PNGs, own PNG encoder (the engine's lives in a package that depends on ThreeD). |

## Conventions

- **Voxel centers.** Voxel `i` spans `[i, i + 1)` voxel units from `SparseAttributeVolume.Origin`; its center is `i + 0.5`.
  World position `p` maps to grid position `(p - Origin) / VoxelSize`. A sample blends the eight centers around it with tent
  weights `1 - |center - p|`; empty neighbors are dropped and the remaining weights renormalized; no occupied neighbor gives zeros
  (and an uncovered texel). This follows `flex_gemm/ops/grid_sample/grid_sample_torch.py`. That file truncates corner coordinates
  with `.int()`, which differs from `floor` only for samples within half a voxel of the grid's minimum faces; this code uses
  `floor`, which is what the CUDA kernel behind `grid_sample_3d(mode='trilinear')` runs (`floor(q - 0.5)`, FlexGEMM `6dd94a85`).
- **UV and texel.** Texel `(x, y)` samples UV `((x + 0.5) / W, (y + 0.5) / H)`; image row 0 is first in the PNG and v = 0. This is
  glTF's convention, so the writer emits UVs as they are. Upstream flips V in `to_glb`, but trimesh flips it again on glTF export,
  so the file's UV equals the internal one (inferred from trimesh behavior, not re-read from its source). `PbrGlbOptions.FlipV`
  exists for callers whose UVs have v pointing up.
- **Z-up to Y-up.** `PbrGlbOptions.ConvertZUpToYUp` applies `(x, y, z) -> (x, z, -y)` to positions and normals (a rotation, so
  winding is unchanged). It is off by default; `Trellis2ImageTo3DPipeline.ToGlb` sets it, and `DoubleSided`.
- **Material packing.** Texture 0 is base color RGB, with alpha in the fourth channel when the material has alpha; texture 1 is
  `R = 0, G = roughness, B = metallic`; both factors 1. `AlphaMode` defaults to OPAQUE as upstream does.
- **Attribute range.** Volume attributes are expected in [0,1] and are quantized as `clamp(round(v * 255))`.
- **Units.** Hole perimeter (`3e-2`) and weld tolerance are absolute mesh units, as upstream; callers scale the mesh to about one
  unit or change the options.

## Where results differ

- Compare geometry before the atlas split. A seam duplicates vertices by UV, so a boundary counted
  by index in the GLB is different from an opening after positional welding. Report both.
- Perimeter repair can leave long narrow slits. Increasing the threshold can close intentional holes.
  Use the opt-in width criterion only on an appropriate scale. Recheck non-manifold edges.
- Chart-wise planar projection differs from xatlas. A highly terraced surface can produce thousands
  of charts even after remeshing. Measure UV coverage, inspect normal orientation and render the
  texture. Missing detail at this stage may originate in geometry.
- The remesh shell can have no boundary edges while sheets touching each other still produce
  non-manifold edges. Check both counts before calling a result watertight.

An opt-in step after the perimeter fill (`MeshCleanOptions.HoleFillMaxWidth`, default 0 = off, so the default output is unchanged). It traces the boundary with `MeshBoundary`, cuts walks that pass a pinch vertex
into simple cycles, and triangulates each cycle by ear clipping without adding a vertex. Ears are ranked by roundness (a sliver along one side of a slit comes last, so the clipping zips across the slit), with a
small penalty for a long new edge and a large one for an ear that folds against the surrounding surface; an ear whose new edge already exists in the mesh is skipped (it would give that edge a third face). A cycle is
filled only when no new edge is longer than the width limit, tried at 1/16, 1/8, 1/4, 1/2 and the full limit so a long edge allowed early does not strand the rest of the loop; a triangle hole counts its own edges.
That is what separates a slit from an opening: a slit of any length zips shut across its width, a cut base or a mouth needs edges as long as itself and stays open. Orientation is unified first, because the patches take
their winding from the faces around the hole.

Wiring: `ShapeMeshFinisher.Finish(mesh, openingWidthRatio:)` (share of the bounding-box diagonal; `DefaultOpeningWidthRatio` is 0.1), `Trellis2Options.CloseOpenings` and `Pixal3DOptions.CloseOpenings` (off by default),
and `fill-holes` takes a `maxWidth` share of the diagonal besides `maxPerimeter` (0 by default). `HoleFiller.Fill` reports what it filled and what stayed open (too wide, unclosable, walks that end at a non-manifold edge).

## Tests

`tests/HartsyInference.ThreeD.Tests/MeshPostProcess`, synthetic meshes only, run with
`dotnet test tests/HartsyInference.ThreeD.Tests --filter "FullyQualifiedName~MeshPostProcess"`. They check topology, bounds,
determinism, UV range and overlap (with an independent polygon-clipping check), BVH against brute force, hand-computed trilinear
values, texel-exact bakes, inpainting smoothness and GLB structure (chunks, accessors, views, PNG payloads). They do not compare
against upstream output; no upstream dump was available.

## Narrow-band remesh (`NarrowBandRemesher`, the `remesh` mesh operation)

Ported from CuMesh `remesh_narrow_band_dc` and `simple_dual_contour` (read as raw sources on 2026-11-14), which upstream `to_glb(remesh=True)` runs (the Gradio app passes `remesh_band=1, remesh_project=0`; the function default for the projection is 0.9). A sparse grid is refined from 32 cells up to the resolution, keeping a voxel while `|distance(centre) - band*voxel| < 0.87 * cell`; the field at a corner is the unsigned distance to the input minus the band, so the zero set is the input offset by the band on both sides, a closed shell however torn the input is. Each voxel gets one vertex (the mean of the linearly interpolated zero crossings of its 12 edges, the centre when none) and each sign-changing edge one quad through the four voxels around it (a quad with a missing voxel is dropped), split along the diagonal whose triangles face most alike; vertices may then move towards the input (`ProjectBack`). `OuterShellOnly` is this engine's addition: it floods the corners outside the shell from just beyond the leftmost corner of each inside component and keeps only the quads whose outside end is in that region, so no hidden inner sheet is unwrapped. Distances come from `TriangleBvh` (exact, threaded); nothing is CUDA-only. Limits of `OuterShellOnly`: the fill runs per separate piece of the shell from its own -x side, a hollow inside a solid wall thicker than twice the band keeps the sheets that face into the wall (an unsigned distance cannot tell it from a closed part inside a hollow one), and the branch where the side cannot be told (the walk reaches the grid edge, both sheets stay) has no test.

Measured on the CPU (8 threads), grid 512, one input per row, then `DecimateStaged` to 500,000 faces, `UvUnwrapper` and a 2048 bake as in `PbrMeshPostProcessor` (surface snapped to the original):

| Input | Faces from the remesh, time, peak working set | Welded boundary / non-manifold edges | Charts at 500k faces | Atlas covered |
|---|---|---|---|---|
| Bust 1, raw (1,487,440 faces, 736,637 voxels), before | | 16,824 / 3,755 | 4,622 | 36.7 % |
| Bust 1, outer sheet only | 2,865,416, 4.6 s, 1.0 GiB | 0 / 243 | 545 | 36.6 % |
| Bust 1, both sheets | 2,866,488, 3.9 s, 1.0 GiB | 0 / 357 | 560 | 36.4 % |
| Bust 2, raw (3,811,232 faces, 1,865,382 voxels), before | | 279,414 / 20,021 | 100,238 | 19.7 % |
| Bust 2, outer sheet only | 4,749,124, 8.6 s, 2.0 GiB | 0 / 20,811 | 18,198 | 32.1 % |
| Bust 2, both sheets | 5,054,024, 6.8 s, 2.0 GiB | 0 / 39,821 | 21,450 | 30.0 % |
| 1024 mesh (1,024,871 faces, already decimated; geometry only), before | | 308,312 / 30,518 | 155,702 | 15.5 % |
| 1024 mesh, grid 1024, outer sheet only | 20,578,820, 38.5 s, 5.7 GiB | 0 / 100,290 | 49,502 | 28.7 % |
| 1024 mesh, grid 1024, both sheets | 22,518,744, 29.2 s, 5.9 GiB | 0 / 233,570 | 91,617 | 17.8 % |

(The 1024 rows use the GLB of the 1024 run as the input and a volume of another subject only to run the bake, so their bake columns mean nothing; the charts and coverage are geometry only.)

### Wiring into the textured post-process (on by default for textured requests)

`PbrPostProcessOptions.RemeshResolution` (0, off, by default) runs upstream's remesh branch of `to_glb`: fill holes, BVH of the original, remesh on the attribute volume's grid (centre and size taken from the volume, scale widened by three bands, as upstream does), `DecimateStaged`, unwrap, bake from the original surface through the BVH; the result carries `Remeshed`, and the GLB material is then single-sided as upstream marks it. `MeshRequest.Remesh` is a `bool?`: null (the default) turns it on for TRELLIS.2 and Pixal3D requests with `Texture` at a grid of 512 or 1024, and leaves it off for shape-only output and at 1536 (it would need several times the host memory of the 1024 one and was not tried); `false` (CLI `--no-remesh`) opts out, `true` (CLI `--remesh`) forces it and is refused without `Texture` or at 1536; other models reject `true`. The default lives in `MeshRemesh.Effective`, which both request mappers and the plan use. The pipeline-level `Trellis2Options.Remesh` / `Pixal3DOptions.Remesh` stay `false` by default for library callers.

`PbrMeshPostProcessor` end to end on the saved real volumes (CPU, 2048 texture, 500,000-face target, defaults otherwise):

| Input | Remesh | Time, peak working set | Faces | Welded boundary / non-manifold edges | Atlas covered |
|---|---|---|---|---|---|
| Bust 1 (736,637 voxels) | off | 21.6 s, 1.6 GiB | 500,785 | 3,444 / 2,606 | 36.7 % |
| Bust 1 | 512 | 28.9 s, 2.3 GiB | 500,000 | 0 / 1 | 37.3 % |
| Bust 2 (1,865,382 voxels) | off | 63.7 s, 2.8 GiB | 509,188 | 224,074 / 20,048 | 19.7 % |
| Bust 2 | 512 | 47.4 s, 3.6 GiB | 499,594 | 0 / 23 | 31.6 % |

### Paint 2.1 on a remeshed mesh: which input size (RTX 3060, 2026-11-14)

Bust 2 (the folded, torn TRELLIS.2 512 output), remeshed at 512 (outer sheet only), then decimated by this engine to the face count shown and textured with Paint 2.1 (`hartsy 3d <obj> --image <png> -m hunyuan3d-paint21`, default 15 steps, 2048 texture, card idle at 829 MiB):

| Input | Faces | Charts | UV triangles cover | Welded boundary / non-manifold edges | Time | Card peak | Engine chart warning | By eye |
|---|---|---|---|---|---|---|---|---|
| Not remeshed, decimated (it stops at 193k) | 192,958 | 78,329 | 9.0 % | 42,767 / 197 | 122 s | 11,465 MiB | yes (2.5 faces per chart) | torn, shard-like surface, speckled |
| Remeshed, 40k | 40,077 | 13,321 | 23.5 % | 350 / 50 | 123 s | 10,046 MiB | yes (3.0) | coherent texture, geometry destroyed: the face is faceted with star artifacts |
| Remeshed, 100k | 99,957 | 13,830 | 31.6 % | 530 / 65 | 115 s | 10,090 MiB | yes (7.2) | good geometry, even texture with small dots |
| Remeshed, 193k | 192,889 | 15,196 | 32.4 % | 619 / 129 | 118 s | 10,049 MiB | no | best: smooth surface, even texture |

On this subject, reducing 4.6 million faces to 40k destroyed facial detail. At least 100k faces
retained more detail. Chart count stayed between 13000 and 15000. Inspect sharp features before
generalizing the decimation target.
