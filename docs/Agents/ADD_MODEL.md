# Add a model

<model>

For a new release, use the [end-to-end skill](skills/add-model/SKILL.md). These rules apply to every port.

1. Compare the upstream implementation, real checkpoint header and sibling model. Map keys, shapes,
   dtypes, prediction type, masks and ownership. Keep tokenizer and config metadata. Parse pickle only
   through the safe subset. Repack once at load. Choose precision from evidence and report quantization loss.
2. Reuse backend ops and shared layers. Register Engine dispatch, catalog and [recipe](ENGINE_PATTERNS.md#recipe-contract).
   Map class IDs and metadata through [variants](ENGINE_PATTERNS.md#model-variants).
   For video, follow [planning](ENGINE_PATTERNS.md#video-planning-contract).
3. Compare shared saved noise and embeddings, then real weights, output and consumer behaviour.
   Matching seeds can produce different tensors. Bisect the first divergence before considering a tolerance change.
   Use [resource guards](../CODE_STYLE.md#testing) and [record the evidence](../README.md#maintenance).

</model>

Check legacy `attention_head_dim` for a head count, missing shape dimensions for zero, gated splits for the
last axis, CLIP final norm and timestep order. Read BF16/F16 through the correct storage type.
FP32 diagnostic scales for elementwise, norm, GEMM, attention and full denoiser are roughly
1e-7, 1e-6, 1e-5, 1e-4 and 1e-3 respectively. Define acceptance separately.
