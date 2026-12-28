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

## Reproducing layer 0

Use a separate environment with PyTorch, NumPy and safetensors. Place the linked model source
`modeling_bailing_moe_v3_3.py`, `gate.py` and `naive.py` in one source directory. The reference checks each source
digest and executes only the CPU reference functions, with ordinary PyTorch convolution and linear operations in
place of the fused CUDA calls. It never downloads weights. Supply either the full local first shard or an
extracted safetensors file preserving every layer-0 tensor and its name. For an extracted layer, add
`--embedding-rows <file>` with the five BF16 embedding rows concatenated in the token order above (40,960 bytes).

```powershell
python tests/python-reference/ling33_flash/dense_layer.py --sources $sources --shard $shard --out $emptyDirectory
$env:LING33_LAYER0 = $shard
$env:LING33_CONFIG = $configPath
$env:LING33_INPUT_F32 = Join-Path $emptyDirectory input.f32
$env:LING33_REFERENCE_F32 = Join-Path $emptyDirectory reference.f32
$env:LING33_ARTIFACTS = $emptyDirectory
dotnet test tests/HartsyInference.LLM.Tests -c Release --filter FullyQualifiedName~Ling33Flash --logger 'console;verbosity=detailed'
```

The optional `LING33_ARTIFACTS` directory receives the cached 5 × 4096 result as row-major F32.
The 328,009,264-byte extracted layer used in the recorded test had SHA-256
`6fbd8fd715d9ebfc791ddf1fdf796bfa27feeb6207c0bbdce68b88099ff5b41a` (repacking can change the header).
Input F32 SHA-256 was `c8b0c64dda51faf3ab7fc6f848894e88ff4e773018b50624e45a787cbc151647`.
The PyTorch output was `881fdda45d9a149b67869904a51d48379b4861e744dd995142fb866877c5a99e`.
Compare numerically across different CPU implementations.

| CPU path, two threads | Trial 1 | Trial 2 | Trial 3 |
| --- | ---: | ---: | ---: |
| PyTorch reference, five tokens | 387.44 ms | 306.45 ms | 300.07 ms |
| Hartsy F32, five tokens | 250.10 ms | 227.65 ms | 234.18 ms |

The Hartsy layer load and expansion took 3140 ms separately. Concurrent machine load varied, so these are
observed times for one layer, without a controlled throughput comparison. See the
[parity record](../Checklists/PARITY_VERIFICATION.md).

## Sparse attention and routing checks

Use all attention tensors from layer 7 and the layer-4 gate and selection bias. Reference source, quantization and
F32 tolerances are the same as for layer 0. Exercise the released 2048-token selection budget and a reduced
four-token budget over thirteen rows so a complete block must be dropped. The smaller budget is a test override.
Compare all attention output values with cosine similarity ≥ 0.99999 and maximum absolute error ≤ 0.001,
require identical selected expert IDs for the 8-of-512 route and expert weights within 0.00001.
Neither check is an end-to-end generation test.
