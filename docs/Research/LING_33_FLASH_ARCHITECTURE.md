# Ling-3.3-flash decoder

The [MIT release](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c)
uses [BailingMoeV3VL](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/modeling_bailing_moe_v3_3.py).
Its [configuration](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/config.json)
specifies 72 layers at width 4096. The 53 shards store E4M3 projections with inverse scales per 128 × 128 block.
The router and small parameters retain floating-point storage.

| Component | Reuse and scope |
| --- | --- |
| 63 Kimi Delta Attention (KDA) layers | Shared causal convolution and channel-decay recurrence. Both forget and output gates use a direct projection. |
| First four layers | KDA plus dense 10240-wide SwiGLU. The initial decoder work targets these layers. |
| Remaining FFNs | Grouped sigmoid routing with a selection-only expert bias and 8 of 512 routed experts. Check the per-layer clamp before sharing BailingV2 routing. |
| Every eighth layer | MLA with a compressed sparse indexer, four-token weighted pooling and interleaved rotary encoding. Requires a separate attention path. |
| Image and video | The release includes Qwen3-VL-style vision blocks, a multimodal processor and its own chat format. |

## First-layer reference

Use the complete `model.layers.0.` tensors from the first shard, including every inverse scale, and five rows of
`model.word_embeddings.weight`. The release tokenizer encodes “The capital of France is” as 678, 7706, 300, 11406, 341.
Dequantize to F32 for both runs. Check the prefill and the cached decode outputs after both residual additions.
Use the upstream [lower-bounded gate](https://github.com/fla-org/flash-linear-attention/blob/a9a1da63b84b9255bba4ebb7bdea5989b09c7aa7/fla/ops/kda/gate.py)
and [naive recurrence](https://github.com/fla-org/flash-linear-attention/blob/a9a1da63b84b9255bba4ebb7bdea5989b09c7aa7/fla/ops/kda/naive.py)
on CPU. Require cosine similarity ≥ 0.99999 and maximum absolute error ≤ 0.001 over all 20,480 values,
allowing for floating-point reduction order and folding the forget gate's channel scales into the projection.

This is a layer test. It does not establish text generation, vision support, full-sequence performance or service readiness.
