# Inkling 2 Mini checkpoint formats

Header survey on 2026-12-31. All 39 target GGUF files below declare `inkling2_loop`. The count
excludes importance matrices, projectors and drafts. Each link pins the exact repository revision.

| Source | Target files inspected | Tensor descriptors per file |
| --- | --- | --- |
| [ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) | BF16, Q8_0, IQ4_NL, NVFP4 | 704 for the first three, 744 for NVFP4 |
| [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) | All 10 UD variants from IQ1_S and IQ1_M through Q8_K_XL | 744 |
| [bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/ad66863fd3b7f3236c0b7a0862412c9e00f78a6e) | All 24 root target files from IQ2 through bf16 | 704 |
| [jale](https://huggingface.co/jale/Inkling-2-Mini-GGUF/tree/4928fe0d47061d5bb218c0ae7c20d231a70999e4) | NVFP4 | 752 |

## Reading expert weights

- Inspect each bank's tensor type. In GGUF axis order, `blk.N.ffn_gate_up_exps.weight` has shape
  `[2304,2304,128]` with all gate rows followed by all up rows. The down projection has shape
  `[1152,2304,128]`. Its row width cannot hold a whole number of 256-element K blocks.
  For example, bartowski Q4_K_M uses Q4_K, Q5_K and Q6_K in gate/up, Q5_0 and Q8_0 in down.
- Apply the matching `.scale` vector per expert and per projection whenever present. The 744-tensor
  sets carry 40 such vectors, including files requantized with IQ or K codecs. The jale conversion
  adds eight `.mx_scale` grids for its E4M3 banks. Tensor IDs 43 and 24 pair E4M3 data with one
  E8M0 byte per group of 32 inputs.
- The [official release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
  has 1,244 tensors plus a metadata entry in `model-00001-of-00001.safetensors`. Its `w13_weight` interleaves gate and
  up rows. Layers 0–19 use NVFP4 packed low nibble first in U8. Multiply by the E4M3 scale per
  16 inputs and by each expert's `_amax / _outer_scale_denominator`. Layers 20–23 use MXFP8
  with E4M3 data and an E8M0 byte per 32 inputs. The down bank `w2_weight` uses the same scale
  convention as the gate/up bank in that layer.

## Optional DSpark

The official `mtp.safetensors` and Unsloth `dspark-Inkling-2-Mini-Q8_0.gguf` headers describe a
three-layer draft. The GGUF architecture is `dflash` with 58 tensors. Target taps are virtual
layer inputs 5, 23 and 41 plus normalized output 48. A block contains an anchor and seven masks.
The local stages see 1,024 preceding rows, encoded as 1,025 including the anchor in GGUF.
The [converter](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/conversion/inkling2.py)
softmaxes the context mixes and folds the target unembedding into the Markov correction.
See [draft attention](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/src/models/dflash.cpp)
and the [recurrent head](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/src/models/dspark.cpp).

## Reproduction and limits

For each pinned GGUF, request `Range: bytes=0-12058599` from the Hugging Face `resolve` URL.
Read the GGUF v3 metadata and tensor descriptors, grouping type IDs by the suffix after
`blk.N.`. For safetensors read the first eight bytes as a little-endian unsigned JSON length,
then read that many bytes and exclude `__metadata__`. This survey checks headers only.

```powershell
dotnet test tests/HartsyInference.LLM.Tests -f net10.0 --filter "FullyQualifiedName~Inkling2MoeTests|FullyQualifiedName~Inkling2DsparkTests|FullyQualifiedName~Inkling2QuantFileTests"
```

The nine synthetic CPU cases passed in an isolated net10.0 test build. They check mixed expert
banks across the registered GGUF codecs, native scales and ordering, biased routing, and exact
greedy draft IDs against a separate float64 NumPy calculation through rollback and replay.
The file tests additionally load generated GGUF checkpoints for all 26 registered codecs and compare
116 logits per codec with the same down projections widened to F32. They also check that replacing
those weights with zeros changes the logits. See [the hardware checks](../Checklists/Parity/LLM.md#inkling-2-mini)
for the published IQ4_NL checkpoint.
