# GLM-5.4 recurrent text layers

The internal text reference runs token IDs through embedding, the recurrent decoder and the final language head.
It takes a caller-supplied weight source. There is no released checkpoint loader, catalog row or generation claim.

## Sources and scope

- [Z.AI release](https://huggingface.co/zai-org/GLM-5.4/tree/e123c583d8cea643b7fec941d9b4b925a4ca4c2b)
  and [config](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json).
  The API lists 282 safetensors files totalling 780,238,652,828 bytes. Only the public metadata and tensor index
  were inspected. The [custom licence](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE)
  has a notice requirement and special commercial terms for model-as-a-service providers above a revenue threshold.
- [Transformers proposed implementation](https://github.com/huggingface/transformers/blob/c9a275744daae829fea9af9917d3342a50f50fb3/src/transformers/models/glm_loop/modeling_glm_loop.py)
  in [PR 52355](https://github.com/huggingface/transformers/pull/52355), Apache 2.0. The numerical tests use direct
  PyTorch CPU operations on small, independent inputs.

## Why the existing GLM path differs

The engine's `Glm5Next` code reads `glm5_next`, a hybrid of Kimi Delta Attention and NoPE MLA. GLM-5.4 declares
`glm_loop` and `glm_loop_text`. The 78 physical layers all use indexed attention and each visit needs a separate
latent cache. Run layers 0–25 once, 26–53 twice, then 54–77 once. This gives 106 cache slots. The MTP layer at
index 78 is outside that schedule. `GlmLoopSchedule` uses the existing `LoopLayerPlan` for the order.

The indexer lives on layers 0, 1, 2 and every fourth layer after 2. Shared layers borrow the most recent selection
but use their own latent rows. Repeated layers instead look up the selection and the latent cache from the same
physical layer's first visit. They append the current visit's last 128 rows up to the query and use one softmax.
A position in both banks has two representations. Removing duplicates or averaging independent attention outputs
changes the result.

For each cycle, normalize the input to the entire cycle with unit RMS gain. A linear projection and sigmoid yield one
coefficient per token. Scale the change from input to candidate and add it to the input. These gates are stored as
`loop_region_gate_1_0.{weight,bias}` and `loop_region_gate_1_1.{weight,bias}` at the checkpoint root.

## Evidence and open work

`GlmLoopTests` checks the schedule and compares F32 outputs with PyTorch for a three-row damping example and
identity-projection attention under chunk sizes 1, 2 and 3. The absolute tolerance is 0.000002. The attention
reference concatenates the chosen first-pass key with one or two recent keys and calls
`scaled_dot_product_attention` with the same matrix for keys and values. This checks the recurrent operations only.

`GlmLoopTextDecoder` reads a linear-ready `IModelWeightSource` using the published checkpoint names. The main
attention rotates the trailing query coordinates. The indexer rotates the leading ones before Hadamard mixing.
Both use adjacent pairs. All axes of text RoPE advance together. The dense prefix uses SwiGLU. Later layers
combine a shared expert with routed experts. Add the bias only to select experts, then normalize their original
sigmoid scores and multiply by the routing scale. Cache length is committed after projection succeeds.

`GlmLoopTextDecoderTests` exercises a synthetic four-layer F32 model. One prelude layer, two recurrent layers visited
twice and one coda layer give six cache slots. The reference used PyTorch 2.6 CPU, expanded per-head keys and
values and ordinary matrix operations. A common orthonormal rotation cancels out of the indexer's query-key dot
products. Two of three experts and at most two index positions contribute to each row. The four test inputs
are 2, 1, 9 and 5. All 44 logits match within 0.00001 for chunk lengths 1, 3 and 4 and after resetting the cache.
The highest-scoring IDs are 2, 0, 7 and 1. These synthetic IDs have no natural-language interpretation.

A deployment path still needs bounded loading for the release's MXFP8 E4M3 weights and `weight_scale_inv`
UE8M0 scales per 32 columns, tokenizer and text dispatch. The existing square-block F32 scale reader is unsuitable
for this format. The vision encoder under `model.visual` and the separate MTP head require their own validation.
Test against an authorised checkpoint before publishing model support or estimating throughput. The current DSA
reference uses host buffers between backend operations.
