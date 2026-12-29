# Attention compatibility

## Legacy numerical adapters

Keep public dense and token-major `IBackend` SDPA overloads (including GQA) and CUDA/Vulkan wrappers stable.
`AttentionCall.FromScaledDotProductAttention` and `FromTokenMajor` carry `allowF16` through
`AttentionNumerics.FromLegacy`. The resulting `LegacyAssertedBounded` preserves historical routing.
It supplies no proof of QK or PV bounds, saturation permission or safe automatic narrowing.

Keep `AttentionLayerConfig.AllowF16` and the independent single and batched `JointAttentionConfig` choices
until their callers migrate. New model code supplies a [numerical policy](ATTENTION_CONTRACT.md#5-numerical-policy).

## Behavioral and configuration rules

Planning and execution share [preflight](../src/HartsyInference.Core/Backends/Attention/AttentionCallValidation.cs).
A malformed argument raises `ArgumentException` or a subtype. A valid but unsupported layout, non-F32
bias or refused storage format can raise `AttentionUnsupportedException` before writes. Legacy entry
checks may first raise `NotSupportedException`, its base class. Knobs may restrict routes. They cannot
override refused formats.

## Intentional tightening

- Validate finite scale, finite nonnegative softcap, nonnegative windows, block size and host query offset.
- Validate positive extents, head ratio, bounds and nonnegative strides. Output cannot reuse an input
  tensor. The caller must also prevent overlapping buffers behind distinct tensors.
- Require F32 `[Hq]` sinks and ALiBi slopes. Bias must broadcast to the score shape.
  Broadcast along keys can be structurally valid while legacy GPU rows require all Skv columns.
- Keep route-specific limits in their owners, including CUDA Flash's nonempty prefix,
  `qOffset + Sq ≤ kvLen` for causal queries, F16 cache widths and launch bounds.

## Behavior changes outside validation

Follow [planner failure semantics](ATTENTION_CONTRACT.md#6-planning-and-fallback). CUDA F16 D256 Flash
launch failures propagate. A backend without rows refuses execution after validation. CUDA Flash refuses
D above 1024. Materialized F16 CUDA attention adds bias unclamped in F32. An all-`-1e30` row can average
keys uniformly. Use −∞ for exclusion.

## Removal evidence

For each migration record caller, package, model/configuration path, replacement policy, route comparison
and real-generation result. Removing an internal use leaves the public API in place until an explicit
compatibility decision.
