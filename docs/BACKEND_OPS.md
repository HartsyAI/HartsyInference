# Backend op contracts

These rules define results. Use [IBackend](../src/HartsyInference.Core/Backends/IBackend.cs)
and its partial files for signatures, [contracts](../src/HartsyInference.Core/Backends/Contracts/)
for validation and [host references](../src/HartsyInference.Core/Backends/Host/) for executable semantics.
Check [parity cases](VERIFICATION.md#op-parity) for coverage. A plausible image cannot establish op parity.

Jump to [layout](#strided-views), [rotation](#rotary), [modulation](#normmodulate),
[gates](#glu), [sampling](#guidedeulerstep), [indexing](#row-index-ops),
[attention](#neighborhoodattention), [quantization](#fakequantizeuniform),
[scan](#framedeltascan) or [execution](#execution-requirements).

## Strided views

[StridedView](../src/HartsyInference.Core/Backends/Layout/) describes 1–8 extents, a nonnegative
stride per axis and an offset in elements. Zero stride broadcasts. Views compose without copying.

| Call | Result |
|---|---|
| `StridedView.Of(shape)` | the whole tensor, row-major |
| `Reshape(dims)` | new extents over a contiguous view, same elements |
| `Select(axis, i)` | fixes an axis and drops it |
| `Slice(axis, start, length, step)` | keeps `length` positions from `start`, every `step`-th |
| `Permute(order)` | reorders axes |
| `Broadcast(axis, count)` / `Unsqueeze(axis)` | inserts a stride-0 axis |
| `VectorAlong(dims, axis)` | a vector broadcast over every other axis (a per-channel bias) |

`StridedCopySpec` pairs equal extents. `Gather(view)` packs the destination row-major from element 0,
`Scatter(view)` packs the source. `StridedCopies` provides `SliceAxis`, `ScatterAxis` and
`RepeatInterleave` (including GQA head expansion).

## CopyStrided

`StridedCopyReference.Copy` · `StridedCopyContract.ValidateCopy`

```
output[dst(i)] = input[src(i)]   for every multi-index i of the spec's extents
```

Copy bits between disjoint tensors of the same nonquantized dtype (1, 2, 4 or 8 bytes).
Both views must fit. For each destination axis of extent >1, require a positive stride
larger than the span of preceding axes in ascending stride order. No writes may overlap.
Preserve untouched output bytes. A full permutation may replace the destination buffer.

`StridedCopyContract` drops unit axes and coalesces adjacent axes contiguous in both views.

## AccumulateStrided

`StridedCopyReference.Accumulate` · `StridedCopyContract.ValidateAccumulate`

```
output[dst(i)] = round(float(output[dst(i)]) + float(input[src(i)]))
```

Use [CopyStrided geometry](#copystrided) and update in place. Both dtypes match (F32, F16 or BF16),
or F32 adds into BF16. Add in F32 and round once to storage, BF16 to nearest even.
Each destination has one writer.

## Pad

`StridedCopyReference.Pad` · `PadContract.Validate`

```
output[o] = input[clamp/reflect(o - before)]   or zero bits outside the input (PadMode.Zero)
```

`PadSpec` adds each axis's before and after counts to its extent. Use one mode throughout.
`Zero` writes zero bits, `Replicate` clamps, `Reflect` mirrors without repeating the edge
(each count below the extent). Fill the entire output in the same 1, 2, 4 or 8-byte dtype.

## Pixel shuffles over CopyStrided

`PixelShuffles` builds [CopyStrided](#copystrided) views from a `ShuffleSpec`.

| Field | Meaning |
|---|---|
| `PackedLayout`, `UnpackedLayout` | `ChannelsFirst` (`[B, C, T, H, W]`) or `Tokens` (`[B·T·H·W, C]` rows) on each side |
| `Batch`, `Frames`, `Height`, `Width`, `Channels` | the packed grid and the unpacked channel count |
| `FactorT`, `FactorH`, `FactorW` | sub-positions per packed cell on each axis |
| `Order` | how a packed channel nests channel, time, height and width (`ChannelOrder.CTHW`, `CWHT`, `HWTC`, `HWCT`, `CHWT`) |
| `ChannelRepeat` | packed channels per stored channel (`repeat_interleave` before the shuffle. The repeat must not straddle an axis) |
| `DropLeadingFrames` | unpacked frames discarded from the front (a causal shuffle's duplicated frames) |
| `DropDuplicateFrame` | unpacked frame index 1 dropped and later frames shifted down (SeedVR2) |
| `ChunkStartFrame`, `UnpackedFrames` | this call's position in an unpacked tensor several calls fill |

```
DepthToSpace: unpacked[b,c,t·fT+iT,h·fH+iH,w·fW+iW] = packed[b,order(c,iT,iH,iW)/repeat,t,h,w]
```

Apply frame drops to the unpacked time index. One move suffices without drops, up to three with drops.
`SpaceToDepth` inverts a full shuffle without repeats or drops. Use `UnpatchifyTokens` and
`PatchifyTokens` for DiT grids.

## Rotary

`RotaryReference.Apply` · `RotaryContract.Validate`

```
x0' = x0·c0 − x1·s0        x1' = x1·c1 + x0·s1        for every pair (x0, x1) with entries (c0, s0), (c1, s1)
```

Round products and sums separately for bit equality. No fused multiply-add. `RotarySpec` aligns
`X`, `Cos` and `Sin` over equal in-bounds extents `[B,H,S1,S2,S3,pairs,2]`. Rotate F32, F16 or
BF16 activations in place with F32 tables. Use [unique activation addresses](#copystrided)
and a nonzero stride on the last axis. Device positions require a positive row stride.

| Variation | How the views express it |
|---|---|
| interleaved `(2i, 2i+1)` or rotate-half `(i, i+half)` pairs | the pair axis and the pair-element stride of `X` (`RotaryViews.Create` with `RotaryPairing`) |
| partial rotation, a rotated slice at an offset | the pair axis cut from `[dimOffset, dimOffset + rotaryDim)` |
| one angle per pair, per element, or duplicated per pair (`RopeTableLayout`) | the table's pair-element stride: 0, `half`, or 0 over a step-2 pair axis |
| tables per position, per batch, per head, per grid axis | broadcast (stride 0) table axes |
| token-major, head-major, packed rows, 3-D grids | the activation base view (`RotaryViews.TokenMajor`, `HeadMajor`, `Rows`, `Grid`, `Explicit`) |
| a captured decode step | `AtDevicePosition(handle, slot, rowStride)` — the table offsets grow by `position[slot] · rowStride` at run time |

`RmsNormRotary` applies full-row RMS norm and rotation to token-major rows and emits token-major
or four-axis head-major output. The default uses `RmsNorm`, `Rotary` and `Permute0213`.
CUDA fuses the `RotaryViews.SplitRows` rotate-half case with one angle per pair.

## QKV decode epilogue

`QkvDecodeReference.Apply` · `QkvDecodeContract.Validate`

```
q' = rotate(norm(q), position)      k' = rotate(norm(k), position)      kCache[h, position] = k'_h      vCache[h, position] = v_h
```

`QkvDecodeCall` takes read-only, in-bounds F32 sections (`Fused`, `QkPlusV` or `Separate`).
Use the query offset in the device position buffer. A position past the last cache slot writes nothing.
The host reference takes a position directly.

- Norm is absent or `x · rsqrt(mean(x²) + eps) · w` per head or across the full section.
  Match weight width to that choice. Use the [rotary formula](#rotary) and F32 tables
  `[rows,headDim]` covering the cache. Rotated width is even and ≤ headDim. Interleaved pairing
  requires width 0 and identity entries for unrotated lanes.
- Q output is F32 `[1,heads,1,headDim]` disjoint from all sections. Both caches use
  `[1,kvHeads,maxSeq,headDim]` and the same dtype, F32 or F16. Round F16 to nearest and saturate at ±65504.
- The default uses `CopyStrided`, `RmsNorm`, `Rotary` and `KvCacheAppendDev`. Require bit equality
  for a fused implementation.

## NormModulate

`NormModulateReference.Apply` · `NormModulateContract.Validate`

```
y[r, d] = (norm(x[r, :])[d] · w[d] + b[d]) · s[m(r), d] + t[m(r), d]        every absent term dropped
```

Use the last dimension or channel axis 1 in `[N,C,...]`. `WithAffine` applies learned weights and bias.
`WithModulation` operates only on the last axis. `Raw` multiplies by s, `OnePlus` by 1+s.

| Norm | Definition |
|---|---|
| LayerNorm | `(x − mean) · rsqrt(var + eps)`, biased variance |
| RmsNorm | `x · rsqrt(mean(x²) + eps)` |
| L2Norm | `x · sqrt(n) / max(‖x‖₂, eps)` |
| None | Affine and modulation only, bit exact |

| Variation | How the spec expresses it |
|---|---|
| one vector for every row, or `[B, D]` over each batch of `[B, S, D]` | `ModulationSpec.Broadcast(x, s, t, mode)` — rows share a modulation row in equal runs |
| one modulation row per token, gathered | `ModulationSpec.RowIndexed(x, s, t, rowIndex, mode)` with an I32 index |
| scale and shift cut from one packed `[mods, k · D]` projection | `ModulationSpec.Packed(mod, rowStride, scaleOffset, shiftOffset, rowsPerMod, mode)` |
| explicit addressing | the constructor with row stride, offsets, rows per modulation row (0 shares row 0) |

Require positive epsilon for a norm. The reference sums in F64. Allow tolerance for F32 reductions.
Input and output independently use F32, F16 or BF16 with equal counts. Keep output disjoint.
Use F32 vectors of row width covering every referenced row and one I32 index per row when indexed.
`LayerNormNoAffine` and `AffineBroadcastLastDim` are special cases.

## ChunkActivate

`ChunkActivateReference.Apply`

```
outputs[c][r, d] = act_c(x[r, c · width + d])        act ∈ {identity, 1 + x, tanh, sigmoid}
```

Split F32 `[rows,count·width]` into up to eight F32 `[rows,width]` outputs.
Use one `ChunkActivation` per chunk. Allow math-library tolerance for tanh and sigmoid.

## Glu

`GluReference.Apply` · `GluContract.Validate`

```
out[r, i] = act(gate[r, i]) · value[r, i]        gate and value the two halves of input row r, in the order the spec says
```

Match F32, F16 or BF16 across input and output. Halve the last extent. `GluGateHalf` selects
the first or second half as gate. `GluActivation` selects Silu, GeluTanh, GeluErf or Situ.

- Situ uses `β · tanh(g/β) · sigmoid(g)` and caps the value at `β_lin · tanh(u/β_lin)`.
  Both betas must be finite and positive. See `GluSpec.SituBeta`, `SituLinearBeta` and `SituDefaults`.
- Use sign-aware sigmoid. CUDA tanh GELU uses `2 · sigmoid(2x) − 1` for tanh.
  `GluEmitQ8` can also emit a Q8_1 sidecar.

## GroupScale

`GroupScaleReference.Apply` · `GroupScaleContract.Validate`

```
out[r, group] = f(gates[offset + r · stride + group]) · in[r, group]        or  out[r, group] += that, a zero gate skipped
```

`GroupWidth` is the element count per gate (0 for a whole row). Choose Identity or TwoSigmoid.
Gates use F32 or the activation dtype. Output may alias input. Use `PerRow` for token masks,
`PerGroup` for head gates and `Column` with accumulation for one expert's routing column.

## LinearFused

`LinearFusion` applies optional input `GroupScale`, GEMM, then `LinearActivation`.
`ComposeLinearFused` scales a copy. CUDA can fuse GELU into resident int8 dequantization
or F16 head gating into activation quantization.

## HcGatedRead, HcGatedWrite

```
xn[t, g, c]  = x[t, g, c] / sqrt(mean_c x[t, g, ·]² + eps) · normScale[g, c]     (Qwen4: 1 + hc_norm)
low[t]       = silu(down · xn[t] / n)                          down [r, n·d]
mixed[t, c]  = Σ_g sigmoid(up · low[t])[g·d + c] · xn[t, g, c] / n   up [n·d, r]
inject[t, g] = 2 · sigmoid(injectWeight · xn[t] / n)[g]         injectWeight [n, n·d], optional
out[t, g, c] = residual[t, g, c] + inject[t, g] · sub[t, c]      (the write)
```

F32 stream of n groups of width d. `HcGatedCompose.Read` and `Write` define the backend
composition. Compare against `GatedResidualHost` per row. CUDA's fused read needs ≤8 rows,
d and r divisible by four and enough shared memory. Larger reads can use row kernels or composition.

Check `HcGatedReadsQ8_0` before passing packed down, up and inject weights. Results must match
reading decoded F32 weights. Keep F32 copies for backends that require them.

## SsmGatedDeltaStep

```
mixed   = [qk | v]                                   one token, F32
q, k, v = conv-and-split(mixed, history, convW)      SsmConvSplitPrefill: history advances in place; q and k L2-normalised, q scaled
output  = delta-scan(q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, state)
                                                     SsmDeltaPrefill, or SsmDeltaPrefillSigmoidGate (Qwen4) with sigmoidGate
```

One F32 decode token. `ComposeSsmGatedDeltaStep` concatenates the projected rows and runs
the two operations above. CUDA uses the composed path for widths beyond `SsmDecodeStepMaxHeadDim`,
conv kernels smaller than 2, disabled `numerics.ssmScanStaged` or missing fused module.

## NgramGateConvStep

```
ns   = rmsnorm(stream) and nk = rmsnorm(key) per group of d channels        gain 1 + w, sums of squares in double
s    = nk · query / sqrt(d);   gate = sigmoid(sign(s) · sqrt(max(|s|, 1e-6)))
gv   = gate · value;           ring[position % rows] = rmsnorm(gv)
stream += silu(dilated causal depthwise conv over the ring at the taps) + gv
```

One F32 Qwen4 token after key/value projection. Use device position. Check `SupportsNgramGateConvStep`
or retain the host `Qwen4PleLayer`. No composed default. Synchronize ring state via
`CatchUpNgramHost` before returning to the host layer. Allow float reduction rounding on CUDA.

## MoeRoute dense table

Optional `dense [T,E]` holds each token's routing weights at its expert IDs and zeros elsewhere.
Use `GroupScale.Column` to accumulate one expert at a time.

## GuidedEulerStep

`GuidedEulerReference.Apply` · `GuidedEulerContract.Validate`

```
guided[i] = g · cond[i] + (1 − g) · uncond[i]          GuidanceForm.Lerp
          = uncond[i] + g · (cond[i] − uncond[i])      GuidanceForm.Extrapolate
ratio     = clamp(‖cond‖₂ / (‖guided‖₂ + eps), Min, Max)   over the whole tensor (Global) or each last-dimension row (PerRow); 0 when the denominator is 0
z[i]     += guided[i] · ratio · delta                   in place; ratio is 1 for GuidanceNorm.None
```

Use the model's blend form because F32 can distinguish them. Accumulate norms in F64.
F32 predictions may alias each other, never the latent. Zero delta leaves the latent unchanged.

- `Lerp(1, delta)` with one prediction gives unguided Euler. A zero latent and unit delta return blended logits.
- `GlobalNorm` rescales the whole tensor. `RowNorm` with zero latent, zero guidance and unit delta
  matches each unconditional row's norm to its conditional row, subject to epsilon. Zero carries no sign there.

## SumProducts

`SumProductsReference.Apply` · `SumProductsContract.Validate`

```
output[g, t] = Σ_r term_t(a[viewA(g, r)], b[viewB(g, r)])     g over the kept leading axes, r over the rest
term         = a·b (Dot), a·a (SquaredA), b·b (SquaredB); the chosen ones in that order
```

Use equal view extents and count repeated elements each time. Inputs are F32 and may alias.
Keep the output disjoint with exactly groups × terms elements. `Over(view)` gives one group,
`PerRow(elements,width)` one per row. `Slice` restricts the range.

Form exact F64 products and sum in F64. Fall back to the reference without F64 arithmetic.
The reference visits in view order. Allow `n · 2⁻⁵² · Σ|term|` for reduction order over n terms,
plus one rounding per result for F32 output. F64 output retains the sum. NaN and infinity propagate.
Reading via `ProductSums.DotAndSquaredB` synchronizes with the host.

## TopKGuidedLogits

`TopKGuidedReference.Apply` · `TopKGuidedContract.Validate`

```
threshold = the K-th largest cond[r, ·]
out[r, i] = cond[r, i] < threshold ? −∞ : uncond[r, i] + (cond[r, i] − uncond[r, i]) · g
```

F32 `[rows,width]`, `1 ≤ topK ≤ width`. Keep all threshold ties.
Excluded logits must be negative infinity.

## Row index ops

`RowIndexReference` · `RowIndexContract`

```
GatherRows      output[m] = input[indices[m]]
ScatterAddRows  output[indices[m]] += weights[m] · input[m]     weights optional (1 without); each destination row named at most once
GatherAddRows   h[r] += table[indices[r]]                       for every row of h
```

Rows span the last extent. Use F32 rows and weights, I32 indices. Check range and scatter uniqueness
when `HostBytesCurrent`. Device-only indices are the caller's responsibility. Scatter uses no atomics.
Host spans use `IndexTensor.Rows` and `Values`. `TryGatherRowsResident` requires resident input.

## GridScatter, GridGather

`GridReference` · `GridContract`

```
cell(v)              = (d · Height + h) · Width + w       (d, h, w) = coords[v, FirstCoordColumn .. +2] of a CoordStride-wide row
GridScatter          grid[c, cell(v)] = features[v, c]    in place; every other cell keeps its bytes; each cell written at most once
GridGather           features[v, c] = grid[c, cell(v)]
```

F32 grid `[1,C,D,H,W]` or `[C,D,H,W]`, F32 features `[voxels,channels]` and I32 coordinates.
Check bounds and scatter uniqueness when host bytes are current. `GridSpec.Cube(r,4,1)` reads
`[batch,d,h,w]` coordinates for an r³ grid.

## InterpolateBilinear2D, GridSample2D

`IBackend.InterpolateBilinear2D` · `GridSampleReference.Apply` · `GridSampleContract.Validate`

```
InterpolateBilinear2D  out[n, c, oy, ox] = in[n, c] at (sy, sx)     sy = oy · (H − 1) / (Ho − 1) with alignCorners, else (oy + 0.5) · H / Ho − 0.5
GridSample2D           out[n, c, i, j]   = in[n, c] at grid[n, i, j] = (x, y), times weights[n, i, j] when given
```

Interpolate the four neighbours. Resize clamps to the edge. Grid sampling accepts pixels and both
PyTorch normalized forms. `Zeros` handles each outside corner separately. `Border` clamps the position
before sampling. NaN positions sample zero. Use F32 NCHW input and output with `[N,Ho,Wo,2]` grid.
CUDA must match host multiply/add order and rounding byte for byte.

## NeighborhoodAttention

`NeighborhoodAttentionReference.Apply` · `NeighborhoodAttentionContract.Validate`

```
out[b, t, h, w, head, :] = softmax_j(scale · q · k_j) · v_j     j over the window [t0, t0 + kT) × [h0, h0 + kH) × [w0, w0 + kW)
start(i, n, k)           = clamp(i − k / 2, 0, n − k)             the window slides inward at the borders (NATTEN's rule)
```

Use F32 Q/K/V `[batch,T,H,W,heads,headDim]`. Limit each window extent to its axis and slide inward
at edges. Output has Q's shape or `[tokens,heads·headDim]`. CUDA's tiled width-64 path changes
summation order through online softmax. Disable with `numerics.neighborhoodAttentionTiled=false`.

## BlockSparseAttention

`BlockSparseAttentionReference.Apply` · `BlockSparseAttentionContract.Validate`

```
block      = a QueryBlock or KeyBlock box of its (T, H, W) token grid; blocks and the tokens inside one in raster order
q̄[m], k̄[n] = the mean row of query block m, of key block n                  per (batch, head)
score[m,n] = q̄[m] · k̄[n]                                                    unscaled
read[m]    = the K highest-scoring n, K = (int)((1 − sparsity) · keyBlocks)  truncated in double precision
out[i]     = Σ_j softmax_j(scale · q[i] · k[j]) · v[j]                       i in block m, j over the keys of read[m]
```

Implements top-k `flash_attn_bsa_3d` from meituan-longcat/LongCat-Video
`58eb336edc5c8c63389838727e40b8c18434e54e` (4×4×4 blocks, sparsity 0.9375).
CDF thresholds, extra sink/neighbour blocks and attention masks are unsupported.
Use separate calls for query groups with restricted keys. See [attention](ATTENTION_CONTRACT.md#3-scores).

- Supply normalized, rotated, head-major Q/K/V `[B,H,S,D]` with equal head counts.
  Query and key T/H/W grids and blocks may differ. Pad each grid to whole blocks.
  Use disjoint output in query order. Sparsity ∈ [0,1]. Scale defaults to `1/√D`
  and affects only token scores.
- Inputs share F32 or BF16. Output can use either. Widen BF16 exactly before all F32 math.
  Reduce means in raster order and dot products in channel order. Upstream BF16 rounding
  of means and scores can select different blocks.
- Lower index wins a block tie. NaN outranks all numeric block scores, unlike [SparseTopK](#sparsetopk).
  Token NaNs propagate. K=0 or all token scores −∞ gives a zero row.
  Optional I32 `selected [B,H,queryBlocks,K]` reports ascending block indices.
- Match indices exactly. Relative RMS limits are 1e−5 for F32 and 1e−4 for BF16. BF16 must also
  equal the kernel's F32 result rounded to nearest even.
- Check `HasBlockSparseAttention`. Unsupported calls raise `AttentionUnsupportedException`
  without automatic fallback. Each operand and selection must fit `int.MaxValue` elements.

| Device | Limits and implementation |
|---|---|
| [CUDA](../src/HartsyInference.Cuda/CudaBackend.BlockSparseAttention.cs) | D = 16, 32, 64, 128. Selection fits (default shared bytes − 544)/4 key blocks, 12,152 at 48 KiB. Widths 64 and 128 need 50,176 and 82,944 bytes respectively. No Turing build. Online softmax over 64 rows. |
| [Vulkan](../src/HartsyInference.Vulkan/VulkanBackend.BlockSparseAttention.cs) | D ≤128, 7,680 key blocks at 32 KiB. Respect storage-buffer range. BF16 requires 16-bit storage and `shaderInt16`. Online softmax over 16 rows. Driver subnormal flushing or non-nearest rounding can change selection. |

Vulkan splits passes estimated above 2³³ element operations to limit watchdog exposure.
A workgroup column across heads stays whole. Prior dispatches may share a submission.
Captured graphs submit whole. See [dense comparison](../benchmarks/attention/reports/block-sparse-3060.md).

## FakeQuantizeUniform

`FakeQuantizeReference.Apply` · `FakeQuantizeContract.Validate`

```
out[i] = low + trunc((clamp(in[i], low, high) − low) / (high − low) · (levels − 1)) / (levels − 1) · (high − low)
```

F32 with `low < high` and at least two levels. DIAMOND uses (−1, 1, 256).

## FourierEmbed

`FourierEmbedReference.Apply` · `FourierEmbedContract.Validate`

```
row = [ x₀ … x_{D−1} (IncludeInput) | sin(x_c · 2^b) for c, then b | cos(x_c · 2^b), the same order ]      width = (IncludeInput ? D : 0) + 2 · D · bands
```

F32 `[count,D]` coordinates with at most 30 bands. Hunyuan3D uses (3, 8, IncludeInput=true).

## SparseTopK

`SparseTopKReference.Apply`

```
indices[r, :] = ascending columns of the k = min(topK, cols) best scores[r, :]; a column ≥ limits[r] becomes −1, any other + offset
```

F32 `[rows,cols]` scores, I32 `[rows]` limits, I32 `[rows,k]` output. Use `float.CompareTo`.
NaN ranks last, signed zeros tie and the lower column wins ties. Match indices exactly.

## MergeWindowTopK

`WindowTopKMergeReference.Apply`

```
rows[t, :] = [ topk[t, :n] | seq−w … seq−1 | −1 … ]      seq = positions[t] + 1, n = min(max(seq − window, 0), topkCols), w = min(seq, window)
```

I32 throughout. Copy top-k entries unchanged. Output width ≥ topkCols + window.

## BlockDiagonalLinear

`BlockDiagonalLinearReference.Apply`

```
output[m, g·R + r] = Σ_d input[m, g·D + d] · w[g·R + r, d]      w F32, or e4m3(code) · scale[row / blockRows, d / blockCols]
```

F32 `[...,G·D]` input, `[G·R,D]` weight and F32 `[...,G·R]` output. Lay the FP8
`weight_scale_inv` grid over the full matrix. CPU sums F32 weights in order in float.
For FP8 use `Fp8BlockLinear` arithmetic, matching it for one group. Allow GPU float tolerance.

## Exp, Reciprocal

`ElementwiseMathReference.Exp` · `ElementwiseMathReference.Reciprocal` · `ElementwiseMathContract.Validate`

```
out[i] = e^in[i]        out[i] = 1 / in[i]
```

Disjoint F32 or BF16 operands of equal element count, possibly different shapes and dtypes.
Compute in F32 and round once, BF16 to nearest even. IEEE division maps ±0 to ±∞.
Allow math-library tolerance for exp.

## FrameDeltaScan

`FrameDeltaScanReference.Run` · `FrameDeltaScanReference.Validate`

```
per head h, frame t:  G_t = Σ_s β k kᵀ   U_t = Σ_s β k vᵀ   S ← d_t·(S − G_t·S) + U_t
F_t = S after frame t (forward, inclusive)      R_t = S from frames after t (reverse, exclusive)
out[n = t·spatial + s, h, :] = q[n, h, :] · (F_t + R_t)
forward S before frame 0 = initialState (or 0)   finalState = F_{frames−1}   reverse S always starts from 0
```

F32 token-major Q/K `[N,heads·keyDim]`, V `[N,heads·valueDim]` (null means 1 with valueDim=1),
beta `[heads,frames,spatial]` and decay `[heads,frames]`. All tokens of one frame update together.
Optional initial and final states are distinct F32 `[heads,keyDim,valueDim]`. Carry the forward state
between chunks. Reverse contributions stop at the chunk boundary.

CUDA uses three batched GEMMs at backend F32 precision (default TF32), with intermediate
allocations and per-call pointer uploads. This path cannot be captured.

## DepthwiseConvGlu

`DepthwiseConvGluReference.Run`

```
d = depthwise_k×k(act(input)) + bias        output = d[..., :H] · SiLU(d[..., H:])        act = SiLU or identity
```

Channels-last F32 or BF16 `[frames,height,width,2H]`, values then gates. F32 taps `[k,k,2H]`
and optional bias `[2H]`. Stride 1, zero padding k/2. `inputSilu` selects the input activation.
Round the product once to the input dtype, output width H.

## UcpeTransform

`UcpeTransformReference.Run`

```
first headDim/2 of each head:  y[4g..4g+3] = M_n · x[4g..4g+3]          (per-token 4×4 matrix)
last headDim/2:                (x0, x1) → (x0·c − x1·s, x1·c + x0·s)   (angle at the pair's even index)
```

F32 token-major input/output `[N,heads·headDim]`, row-major matrices `[N,4,4]`,
cos and sin `[N,headDim/2]`. Negate sin for inverse rotation.

## DepthwiseConvFrames

`DepthwiseConvFramesReference.Run`

```
out[t, s, c] = Σ_j weight[c, j] · input[t + j − pad, s, c]      (zero outside the clip)
```

F32 token-major `[frames,spatial,channels]` input/output and `channels·taps` F32 weights.

## RmsNormRelu

```
out = max(x · rsqrt(mean(x²) + eps) · w, 0) · scale      per row of weight.ElementCount values
```

Compose `RmsNorm`, `LeakyRelu(0)` and `Scale`. CUDA fuses F32. Shapes may differ at equal count.

## SelectiveScan

Mamba-1 runs in F32 per row and channel in frame order.

```
h = exp(delta · a) · h + delta · b · u
y = dot(c, h) + d · u
```

Multiply y by SiLU(z) if gated. Carry state between calls for streaming.
[SelectiveScanReference](../src/HartsyInference.Core/Backends/Host/SelectiveScanReference.cs)
accepts up to 256 states per channel. [CUDA](../src/HartsyInference.Cuda/CudaBackend.SelectiveScan.cs)
falls back to the reference if its module or state capacity is insufficient.
[Vulkan](../src/HartsyInference.Vulkan/VulkanBackend.SelectiveScan.cs) handles the full reference range.

## ClipOkLabGamut

`OkLabGamutReference.Apply`

```
out = normalize(okLab(clamp(linearSrgb(denormalize(x)), 0, 1)))        x planar: [3, ...] or [1, 3, ...]
```

Use the model's `OkLabNormalization` and clip each linear sRGB channel.
Disjoint F32 tensors of identical shape. Allow cube-root library tolerance.

## Execution requirements

Check the backend override and the default body before assuming device residency, one launch,
no scratch or graph safety. Pass geometry by value on captured paths. Avoid host reads and syncs
for resident operands. Global guidance needs a reduction before update, large `SumProducts`
can use partial sums and [FrameDeltaScan](#framedeltascan) uploads pointers. See
[verification](VERIFICATION.md) and [attention support](ATTENTION_SUPPORT.md).
