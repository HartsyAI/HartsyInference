# Attention contract

Use [AttentionHostReference](../src/HartsyInference.Core/Backends/Attention/AttentionHostReference.cs)
as the executable reference where it supports the call. [Admission](ATTENTION_SUPPORT.md) distinguishes
required cases from optional features. A model producing plausible output cannot establish conformance.

## 1. Operands and shapes

For batch `b`, head `h` and query `i`, compute
`o[b,h,i,:] = Σ_j p[b,h,i,j] · v[b,g(h),j,:]`, where `g(h) = floor(h / (Hq / Hkv))`.
Require positive extents and `Hq % Hkv == 0`. Q/K share width Dqk, V/O share Dv. MLA can use different widths.

Count offsets and strides in elements along batch, head, row and dimension. Head-major, token-major and
fused QKV slices must stay within storage. Vectorized reads require unit dimension stride and row alignment.
O cannot overlap Q, K or V. LSE is a separate F32 `[B,Hq,Sq]` output.

## 2. Positions and lengths

For logical positions `qOrigin+i`, `kOrigin+j`, causal visibility means `kOrigin+j ≤ qOrigin+i`.
Right-align in the **valid** prefix (`kOrigin=0`, `qOrigin=kvLen−qLen` for ordinary decode).
Read no keys beyond kvLen and write no queries beyond qLen. Cache capacity and bucket size cannot change the result.

- Dense `SequenceLengths` has one key count per sequence, clamped to [0, Skv]. Leave shared positions unset.
  Causal query `i` sits at `length−Sq+i`. Negative positions attend nothing. Noncausal rows see all live keys.
  Refuse windows, blocks, bias, softcap, sinks and ALiBi on this form.
- With I32 `DeviceSequenceLengths[B]`, the current device counts govern replay. Each host bound must
  cover its device count. Only rows declaring that capability may read them.
- For out-of-bounds device positions, guard the address, set device error status and raise at the owning
  step or replay synchronization. A clamped result is invalid.

### Paged KV

One layer shares plain head-major K/V buffers `[1,Hkv,pages × pageSize,D]`.
I32 table row `b` maps logical row `r` to
`table[b, floor(r/pageSize)] × pageSize + r % pageSize`. Replace the table tensor on change and state
the highest referenced page. A single sequence uses a host valid length. With `SequenceLengths`,
each equal-width table line must cover its live keys and length cannot exceed buffer rows.
Ignore unused entries. `DistinctPages` promises no repeated live page within any line. Only then may a
kernel use a page union across sequences. Qwen4 sparse selection uses one sequence per query row.

Check `IBackend.AdmitsPagedAttention`. When required, the caller gathers contiguous rows and records
`PrefixGather`. The host reference gathers the per-sequence form and refuses the single shared-length form.
See [route limits](ATTENTION_SUPPORT.md#optional-capabilities).

### Speculative merge

`IBackend.DecodeTreeMerge` is a separate primitive with `HasDecodeMerge` and `DecodeMergeReference`.
Attend the committed prefix noncausally with lengths and LSE, then merge the bit-selected step rows
using that LSE (−∞ for empty prefix). No keys gives zero. At most 32 rows. All F32 — prefix and output
`[B,S,Hq × D]` may alias, LSE `[B,Hq,S]`, Q `[B,Hq,S,D]`, K/V `[B,Hkv,S,D]`. No planner row.

## 3. Scores

For a visible pair the score is computed in this order; the order is part of the contract:

1. `s = α · (q · k)` with `α` the call's scale. Padding a head dim (40 → 64) never changes `α`.
2. Softcap, when set: `s = c · tanh(s / c)`.
3. Additive terms: `s += bias[b,h,i,j]` (finite, broadcast over any axis with stride 0), and ALiBi: `slope[h] · (kpos − qpos)`
   for a causal call, `−slope[h] · |kpos − qpos|` for a bidirectional one.
4. Hard exclusions remove the pair from the softmax. They are applied after the softcap, so an excluded score can never
   become finite.
5. Sinks, when set, add one extra logit `sink[h]` to the row's softmax denominator with no value.

`p = exp(s − m) / Σ exp(s − m)` over the row's visible pairs and sinks, with `m` the row maximum. LSE, when requested,
is `m + ln Σ exp(s − m)` in natural-log units, sinks included.

A **fully excluded row** (no visible key and no sink) produces `o = 0` and `LSE = −∞`, on every backend.
A `−∞` sink is no sink; a `+∞` sink makes the row's output and LSE NaN.

**NaN propagates.** An output element or LSE whose computation reads a NaN — in Q, K, V, a bias, a sink or an internal scale — is
NaN. No kernel drops a NaN from a maximum or rounds one into a finite value; a quantized kernel may spread it further
(through a shared scale or mean), never less.

## 4. Masks

Intersect visibility and sum finite terms. Apply causal and inclusive window
`qpos − left ≤ kpos ≤ qpos + right` in tokens or blocks of `BlockSize`. Exclude invalid keys,
different segments and explicit boolean exclusions. Broadcast bias by zero strides.
Only exclusions and −∞ bias remove a pair. Finite `log(1e-4)` and `−1e30` remain scores.
Refuse unsupported components. Converting a sentinel changes model numerics.

## 5. Numerical policy

Grant storage, QK and PV multiply, accumulation, softmax, fast exponential, saturation, quantization
(including scale granularity and smoothing) and determinism independently. Record actual formats.
Use F32 accumulation and softmax unless expressly relaxed. `FastExp` needs a measured model grant.
Saturation clips and introduces error. Determinism means repeatability on one device and build.

A call also declares the **bounds** that make a narrowing safe: an element bound per operand and a bound on `|s|`,
derived from the model's geometry, never asserted from a feature's presence. After a per-head RMS norm with gain `γ`
over `D` elements, `|qᵢ| ≤ √D · max|γ|` and `‖q‖₂ ≤ √D · max|γ|`, so `|α q·k| ≤ α · D · max|γ_q| · max|γ_k|`; eps
lowers it, a later scale multiplies it, RoPE preserves it. A bounded score does not make Q or K safe to narrow — their
elements must fit the format themselves — and a bounded V does not bound the PV accumulator, whose bound is
`Skv · max|v|` per row. A permission whose bound is unknown is not granted.

Presets are named sets of permissions; a request preset can only remove permissions from what the call and the model
allow, never add them:

| Preset | Grants |
|---|---|
| `exact` | F32 storage and multiply, TF32 off, no saturation, no quantization, F32 accumulation and softmax. A documented strict computation, still rounded F32 arithmetic: two `exact` kernels need not agree bitwise |
| `bf16` | BF16 operand storage and multiply where the element bounds fit, F32 accumulation |
| `f16` | F16 operand storage and multiply where the element bounds fit, saturation permitted, F32 accumulation |
| `int8` | `f16`, plus INT8 Q/K with per-row or finer scales and K smoothing, plus the P/V format the model's gate selected |

`AttentionNumerics.Refused` excludes a row using a refused format, including input or output storage even
when widened. Use `WideRange` for F32/BF16 where F16 overflows.

Subtracting μ from every key subtracts `cᵢ = α qᵢ · μ` from each row. Plain softmax, exclusions and additive
bias tolerate the shift. Restore before softcap, shift sinks consistently and correct LSE. Correct each
segment separately or decline. Stale means can change quantized bytes.

`Int8AttentionV2Reference` defines statistics, rounding and recurrence. With the same scales, require
bit equality on Q/K/V bytes, scales, K means and INT32 QK products. Output permits summation order and
hardware exp2 within tolerance.

## 6. Planning and fallback

[AttentionPlanner](../src/HartsyInference.Core/Backends/Attention/AttentionPlanner.cs) tries rows in preference
order after pin, capability and runtime checks. A diagnostic plan can report cheaper preparation.
Include copies, padding, masks, casts and iteration in cost and memory budgets.

| Outcome | Required action |
|---|---|
| Malformed | Reject during [validation](ATTENTION_COMPATIBILITY.md) before writes. |
| No admitted row | Plan has no row. Execution raises `AttentionUnsupportedException` with reason. |
| Row returns false without effects | Try next row. Exhaustion raises `AttentionRecoverableException`. |
| Row throws | Propagate unchanged. No fallback after launch failure or output writes. |

Never silently cross devices. A declared `HostReference` lowering must appear in plan and execution evidence
and warn once per gap. Vulkan Flash has such a row. CUDA has none. Callers may explicitly run the host oracle.
Capture failure is local to the attempt.

## 7. Ownership, capture and caching

Snapshot policy per step. Invalidate graphs when its version changes. Warm up plans and scratch before capture.
Keep budgets fixed per signature. Avoid allocation, synchronization and free-memory queries during capture.
Hold leases through replay and in-flight work. Wait for leases before eviction. Serialize shared scratch.

Cache identity includes model, LoRA, positions, dtype, quantization and content version. Bump on mutation.
For appended quantized KV, retain segment statistics and corrections or requantize.

## 8. Conformance

The oracle computes §1–§5 in double precision from the exact values the kernel saw (inputs rounded to their storage
format first). A row passes when it stayed inside its granted permissions and agrees within the tolerance of the
precision it actually used, each relative bound paired with an absolute floor of `tol · max|reference|`:

| Precision used | relL2 |
|---|---|
| F32 | 2e-5 |
| TF32 | 2e-3 |
| F16 storage, F32 accumulation | 3e-3 |
| BF16 storage | 8e-3 |
| BF16 compute | 1e-2 |
| INT8 Q/K | 1e-2, mean abs ≤ 2e-3 |

Negative controls keep the oracle honest: a per-head mask must change the output, a saturating cast must clamp, keys
beyond `Sq` must matter, a fully excluded row must give zero and `−∞`, a smoothed call with a softcap must match the
unsmoothed one.

## 9. Where kernels differ today

These are routing constraints and diagnostics. Check [admission evidence](ATTENTION_SUPPORT.md#current-evidence-and-gaps)
before inferring coverage.

### CUDA

- Aligned cuDNN rows handle strided and batched token-major views. For half types use contiguous head
  dimensions and offsets/strides divisible by eight elements. Outputs and cast F32 inputs cover whole tensors.
  Permutation fallback restricts batches and key-only masks. Equal-head token-major Sage needs the head-major
  route (`HeadMajorForSage` or `numerics.ltx2SageTokenmajor`).
- Native grouped cuDNN competes with `widen.preferred` for eligible Sage, INT8 v2 or F16 flash calls and
  `widen.dense` fallback. Repeat K/V only when needed. Preserve mask, scale and permissions. Record `WidenKv`.
- INT8 v2 requires `numerics.int8AttnV2`, unmasked equal heads, D128, aligned F16/F32 views (16 bytes),
  whole output and both lengths meeting `int8AttnV2MinTokens`. Per-key scales limit outlier effects.
  U8 probabilities below 1/510 of a 128-key tile maximum can disappear. F16 PV avoids that loss.
  V normally scales per channel and tile. Optional rotation uses H4 through 256 keys, signed H128 above,
  on Q and centred K only. Decline when the rotation kernel is unavailable. Recapture after policy changes.
- For F32 GEMMs check `numerics.sdpaNoTf32` at construction. `numerics.noTf32` alone is insufficient.
  Check batched versus per-head GEMM around 256 query rows. Materialized and cuDNN F16 casts differ on saturation.
  Audit F32 Flash prefill narrowing independently.
- The score budget is 2^32 elements per materialization or tile. Larger unmasked F16/BF16 calls can widen
  to tiled F32. F32 permits unmasked or key-masked tiling. Refuse unsupported combinations.
- Free memory can affect tiling and prefill. With `numerics.tileFromDevice`, the tile budget is 1 GiB
  at ≥20 GiB total, otherwise 512 MiB. Streaming gates use `min(total/2, headroom/2)`. Failed allocation
  raises instead of shrinking. Repeat 832×480 and 640×368 on this gate before changing defaults.
  For diagnostics set `HARTSY_TILE_FREE_LOG` with the knob on. Count executed rows, since gate decisions
  include planning probes. See [GPU checks](../tests/HartsyInference.Core.Tests/Backends/SdpaTileFromDeviceGpuTests.cs).

### Vulkan and sparse primitives

- Vulkan dense rows include CM2 F16 D64/128, scalar up to D128, tiled F32 up to D256 and naive.
  `numerics.vkTiledAttention=auto` prefers tiled F32 through D128 and for biased D129–256 scores above
  1 GiB. `all` and `off` control eligible calls. See the [one-card comparison](../benchmarks/attention/reports/vulkan-tiled-f32-ab.md).
- `IBackend.SolAttention` has a CPU reference and CUDA and Vulkan F32 kernels. Match selected blocks
  exactly and output by tolerance. Vulkan routing uses rounded division and square root. Subnormal flushing
  can change selection. Kitchen's `token_aug` remains unresolved because eager and CUDA definitions differ.
- [3D block-sparse attention](BACKEND_OPS.md#blocksparseattention) selects keys from data.
  Like Sol it is separate from `AttentionCall`. Check routing and output independently.
