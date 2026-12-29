# Attention admission

[Semantics](ATTENTION_CONTRACT.md) define the result. This matrix defines required coverage.
Source admission alone establishes no execution evidence.

## Required common subset

Require CPU, CUDA and Vulkan execution, including explicit device-side lowering where necessary.
Host reference execution on GPU fails the requirement. Use contiguous head-major F32 Q/K/V/O,
Dqk = Dv = 64 or 128, B = 1 or 2, Hq = 4, disjoint output and positive finite scale.
Minimum corpus — Sq ∈ {1,3,7}, Skv = 11, scale = 0.125.

| Case | Check |
|---|---|
| M01 | Noncausal MHA with nonzero Q/K/V. Change a late key beyond Sq and compare with the double oracle. |
| M02 | F32 rank 2/3/4 mixed-sign bias, 11 key columns. Broadcast batch, head and query independently with nonzero dot product. |
| M03 | −∞ excludes. Fully excluded rows give exact zero. Check mixed visibility and finite −1e30 separately. |
| M04 | Hkv = 4, 2, 1 with distinct values. Record native grouping or repetition. |
| M05 | Bottom-right causal decode and prefill. qOrigin = 11 − Sq, kOrigin = 0. |
| M06 | Inclusive causal left window 2. Exclude qpos−3 and future keys. |
| M07 | Valid prefix 11 of 16. Change unused tail including non-finites. Record gathers or copies. |
| M08 | Contiguous token-major B=1 MHA/GQA/MQA. Match noncausal head-major oracle. Measure permutations and repetition. |
| M09 | Invalid head ratio, extents, view, bias and alias leave sentinel output unchanged. Distinguish unsupported features. |

Use dense calls for M01–03, Flash where needed for M04–07 and token-major for M08.
Require `AttentionNumerics.Exact` without undeclared TF32, narrowing, saturation or quantization.
Test default and forced knobs, refused formats and grants separately from strict-profile arithmetic.

## Optional capabilities

Outside the common subset, execute correctly or identify the unmet feature, layout, permission or budget
before writing. Separate Kitchen requirements still apply. Check [route differences](ATTENTION_CONTRACT.md#9-where-kernels-differ-today).

| Feature | Limits to check |
|---|---|
| Views, offsets, different widths, token-major batches | Preserve scale, strides and ownership. Record staging. CUDA cuDNN needs alignment. Vulkan token-major is single-batch. |
| Windows, blocks, broadcast, segments, exclusions | Check full composition. Some contract terms lack a current mask field. Verify noncausal windows across devices. |
| Softcap, ALiBi, sinks | Vulkan wide sinks cover unmasked F32 up to D1024 with optional softcap and no ALiBi. Other combinations can reach a declared host row. |
| Empty prefixes and device positions | CUDA Flash requires a live key. CPU rejects device positions. Check replay lifetime and invalid-address status. |
| Speculative merge, Sol and 3D sparse | Separate backend primitives. Test selections, merging, dense accuracy and [block-sparse limits](BACKEND_OPS.md#blocksparseattention). |

### Decode with lengths

`flash.decode.lengths` takes F32 Q and output with F32, F16 or BF16 caches. CUDA supports D64/128/256
and groups up to 16. D256 needs 83,456 bytes shared memory for F32 or 50,432 for half storage.
Vulkan supports 1–8 subgroup widths up to D256, groups up to 8. GPU LSE needs sequence lengths.
The longest sequence can affect reduction order. Compare by tolerance. CUDA additionally supports device lengths.

For [paged KV](ATTENTION_CONTRACT.md#paged-kv) CUDA single causal decode uses power-of-two pages, F32,
D64/128, ≥64 live keys and no sinks or ALiBi. The lengths variant uses power-of-two pages with the decode
limits above. CUDA paged prefill can combine 16 one-row sequences at a time given distinct pages, no LSE,
F32 cache, D128/256, group ≤8 and page size dividing 32. It uses F16 tensor cores with F32 accumulation.
`numerics.pagedPrefillF16=false` selects the decode path. Vulkan needs caller gathering.

## Precision-specific acceptance

Use [conformance tolerances](ATTENTION_CONTRACT.md#8-conformance) for actual compute and storage.
Classify NaN and infinities separately. Check zero references explicitly. Define any missing algorithm
gate before seeing errors. Record QK/PV formats, accumulation, preparation and reuse. Check generation
quality and matched-quality timing independently.

## Failure and ownership obligations

Test [preflight](ATTENTION_COMPATIBILITY.md), [declines and errors](ATTENTION_CONTRACT.md#6-planning-and-fallback)
and [capture lifetime](ATTENTION_CONTRACT.md#7-ownership-capture-and-caching). Require unchanged output
on refusal and no hidden device transfers.

## Current evidence and gaps

The [attention reports](../benchmarks/attention/reports/README.md) include an excluded-row CPU SIMD
NaN finding (M03) and scoped RTX 3060 controls. Recheck current rows before extrapolating across devices
or cuDNN versions. Vulkan host execution is a device coverage gap.

Retain case ID, fixture hashes, device and cohort, policy, executed row and nested fallback, workspace,
oracle and quality results and artifact IDs. Record refusal reasons. Skips, missing assets, unexecuted paths
and observation overflow remain unverified.
