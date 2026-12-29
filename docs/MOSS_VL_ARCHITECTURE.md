# MOSS-VL-Realtime

OpenMOSS video understanding with incremental text and `<|silence|>` (arXiv 2608.15045).
Speech and memory belong to the demo. For runtime coverage check [LLM status](Checklists/MODEL_STATUS_LLM.md).

## Sources

2026-11-08 snapshot. See [MossVlCatalog](../src/HartsyInference.Engine/Registry/MossVlCatalog.cs)
for pinned revisions and file hashes. The official OpenMOSS-Team releases use Apache-2.0.

| Variant | Bytes | Checkpoint trap |
|---|---:|---|
| BF16 SGLANG, five shards | 22,672,742,416 | 895 tensors, separate LM head |
| NF4, three shards | 11,841,998,136 | bitsandbytes double quant. Outer four layers on each end stay BF16. |
| FP8, four shards | 15,729,921,752 | Per-channel self-attention and MLP, dynamic per-token activations. |
| SkyContact GGUF Q4_K | 8,423,234,016 | Third-party, tagged NF4 base. Includes vision, needs adjacent tokenizer.json. |

## Layout

| item | value |
|---|---|
| text decoder | 48 layers, hidden 4096, 32 heads, 8 KV heads, head_dim 128, FFN 12288, vocab 151936 |
| cross-attention layers | `[2, 6, 10, …, 46]`, 12 of them; the other 36 are self-attention |
| RoPE | theta 5,000,000; interleaved M-RoPE, sections `[24, 20, 20]` |
| norms and bias | RMSNorm eps 1e-6; per-head Q/K RMSNorm on every layer; no attention bias |
| embeddings | `tie_word_embeddings: false`; `lm_head.weight` separate |
| ViT | 27 blocks, hidden 1152, FFN 4304, 16 heads, patch 16, merge 2, temporal patch 1, 2304 learned positions |
| deepstack | taps at blocks 8, 16, 24; merger input = 4 × 4608 = 18432 (last block plus three taps) |
| merger out | 4096 (the decoder width); cross-attention reads these features |
| special tokens | image 151655, video 151656, vision start 151652, vision end 151653, separator is a learned parameter |
| dtype | all 895 tensors BF16 |
| checkpoint layout | HF transformers names (`model.language_model.*`, `model.visual.*`) |

Cross gates are layer parameters without `.weight`. In `modeling_moss_vl.py` each of four vision streams
gets separate LayerNorm before concatenation and the two-layer merger. Cross-attention rotates queries
and caches once-rotated vision keys. Apply tanh gates to attention and MLP residuals separately.
Remove GGUF Q/K padding per rotary half (40→36) and V padding per head (80→72).

## Use

`hartsy pull moss-vl-realtime --variant nf4` selects a separate folder. Other choices are `bf16`,
`fp8` and `gguf-q4k`. Keep shard indexes apart from GGUF. `TextService.InputCapabilities` reports
image, video and realtime support. Use [FFmpeg](SETTINGS.md#video-tools) or pass decoded frames.

Realtime sessions append frames and prompts between tokens, compute segment M-RoPE and idle on silence.
The reference has no visual KV window. Reaching capacity fails explicitly.
Check [runtime](../src/HartsyInference.Engine/Services/MossVlRuntime.cs) and `/v1/native/realtime/sessions`.

## Evidence and limits

- Real BF16 vision grid 1×16×24 against a NumPy transcription — max error 7.5e-4 on peak 279,
  relative 2.7e-6. Layers 0–2 cross delta relative 5e-7. Check the delta because gates are ~1e-2.
  Recomputed logits ~1e-6 relative, same greedy token.
- GGUF versus BF16, CPU layers 0–2 relative 5.0e-3, cross delta 6.5e-3. Vulkan matched the CPU result.
  GGUF vision relative 1.9e-6 CPU, 5e-4 Vulkan. Pixel grids matched, 0.2–0.3% of values off by one level.
- Against BF16, NF4 relative RMS 9.3%, 12.2% after Q4_K. Q4_0 drift reached 18% at layer 16
  versus 1.8% for Q4_K. FP8 and its Q8_0 repack both measured 2.7%.
- Original Vulkan runs on 12 GB measured 28.8 tok/s for NF4 + Q8_0 and 9.7 for FP8 + Q4_K.
  At 256², ~325 ms/frame limited realtime throughput. That campaign did not exercise CUDA.
