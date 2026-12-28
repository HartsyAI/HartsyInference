# Mistral 5 Nano and Flash preview

The [Mistral reference fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
implements both models. The checkpoint revisions are
[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29).
The publisher supplies four Nano shards (63,283,851,710 bytes) and thirteen Flash shards (258,257,436,246 bytes),
plus Tekken metadata. Both use the Mistral 5 Ecosystem Open-Weight License. The license has conditions for model-as-a-service
use and a separate exception for temporary internal evaluation. The local checkpoints and source excerpts do not ship with NuGet.

| Decoder contract | Nano | Flash |
|---|---:|---:|
| Hidden width | 3,072 | 5,632 |
| Checkpoint pattern slots | 72 | 92 |
| Decoder blocks | 40 | 52 |
| Gated DeltaProduct mixers | 32 | 40 |
| Sparse NoPE MQA mixers | 8 | 12 |
| Shortcut MoE feed-forwards | 28 | 36 |
| Dense feed-forwards | 4 | 4 |
| Routed expert bias space | Score | Logit |
| Delta log-decay floor | Unbounded | −20 |
| Latent expert input width | 768 | 1,536 |
| Routed expert intermediate width | 4,096 | 7,168 |

Each mixer opens a block. A following dense slot owns its own weights. A following MoE slot contributes a shortcut in
the same block, with its weights under the preceding mixer slot's key. Both select 10 of 512 experts. The reference adds
the learned correction before selection in the variant's specified space. The gathered sigmoid scores stay unbiased,
are normalized over the selected experts, and are multiplied by 3.16. Expert projections have low-nibble-first E2M1
weights and linear E8M0 scales in separate U8 tensors. The two ungated projections enclose a tanh-clamped squared ReLU.
Nano also includes BF16 projection values paired with F32 1-by-32 FP8 scale grids. The reference quantizes those
weights for the projected path. Flash lacks those projection scale companions in its published config.

The decoder requires separate DeltaProduct state and sparse MQA state. DeltaProduct applies decay once per token,
updates the same state three times, and reads it after the third update. Its key and value widths differ. The shortcut
router reads the pre-mixer wide residual. The shared expert reads after the mixer. Existing packed expert and
attention primitives can be reused, while these state and residual schedules require model-specific composition.

## Component evidence

On the i7-9700K, the F32 host path mapped both original expert-0 projections and their scale tensors from
checkpoint slot 12. Only the recorded byte ranges were downloaded. The input at column i was
((i modulo 31) minus 15) divided by 1024. An independent NumPy F64 implementation expanded both matrices first.
The maximum absolute output error was 2.713e-10 for Nano and 1.110e-10 for Flash. This verifies one selected expert
with real bytes and synthetic activations. It does not measure the reference FP8 CUDA model.

The first C# expert calls took 60.11 and 35.94 ms for Nano and Flash respectively. Over 100 repeats, the
corresponding median/p95 values were 9.72/21.58 and 32.61/34.70 ms. NumPy warm medians were 6.04 and 9.85 ms
with pre-expanded matrices. These are component timings. The models did not generate text.

Nano slot 12's indexer query projection packed to the same 1,572,864 E4M3 bytes and 49,152 E8M0 scales
as PyTorch 2.6 on CPU. The first pack took 211.28 ms. Median/p95 over 100 repeats were 11.12/26.49 ms.
The per-token host recurrence test checks three updates with decay only on the first and with the read after the
third. It matches an F64 reference on synthetic inputs. The routing test selects different expert pairs for
the same logits and scores while preserving the unbiased combination weights.

The first trained Nano GDP mixer matches an independent PyTorch F32 layer. A three-token, 3,072-wide
input produced 9,216 output values with maximum absolute error 4.657e-9 and relative L2 4.108e-7. Prefill
and three sequential one-token calls were bit-identical through the carried histories and state. On the
i7-9700K, mapping and conversion took 847.18 ms. First mixer inference took 69.47 ms and 20 repeats took
29.19/51.96 ms median/p95. PyTorch used the same F32 model math and took 104.83 ms on its first call and
35.65/46.93 ms median/p95 thereafter. This run evaluated one trained mixer with deterministic input activations.

The first complete Nano GDP/dense block includes both learned wide residual updates and the published MXFP8 dense
weight conversions. CPU F32 validation on three tokens and three streams matched all 27,648 outputs against
PyTorch with 1.669e-6 maximum absolute error and 4.796e-7 relative L2. Mapping and conversion took 1.155 s.
The first inference took 437.38 ms and 20 repeats took 403.91/556.85 ms median/p95, decoding the FP8 matrices on
each call. PyTorch pre-expanded its FP8 weights and took 281.10 ms first and 67.34/101.18 ms median/p95.
The 774.9 MiB process peak includes mapping and F32 temporaries. This is a reference with F32 activations.

Nano slot 5's original NoPE MQA and sparse-indexer projection weights ran on CPU with a three-token fixture.
The fixture reduces top-k to two so the last token excludes itself. PyTorch picked [0], [0,1], [0,1].
The maximum error over 9,216 C# output values was 2.682e-7. A dense-causal negative control differed by
0.12027. Three incremental calls and a three-token call produced the same output bits. The reference uses
the 128-wide FP8 indexer round trip. This baseline used contiguous F32 for the main K/V cache.
C# first inference was 180.38 ms with 151.23/313.79 ms warm median/p95. PyTorch first was 71.15 ms and warm
38.74/66.00 ms with pre-expanded weights. Process peak was 179.7 MiB.

Nano slot 5's shortcut MoE also ran with the original selected MXFP4 tensors. The ten selected ids were
507, 510, 471, 312, 76, 283, 12, 285, 156 and 117. C# matched 3,072 PyTorch output values to 3.338e-6 maximum
error and 7.56e-7 relative L2. First inference took 362.24 ms and the 20 warm repeats took 196.18/271.64 ms
median/p95. PyTorch cached its decompressed matrices and took 24.53 ms first and 19.82/23.78 ms warm.
Process peak was 247.0 MiB. The CPU reference uses F32 expert activations.

The low-level CPU decoder accepts token IDs and combines the trained-layout block components, final
wide readout and tiled vocabulary projection. A synthetic two-block fixture returned all 36 expected
PyTorch logits within 1.073e-6, with identical batched and incremental output. The full release was not loaded.

The original Nano Tekken file matched an independent rank-based encoder on all eight prompt vectors.
The corpus included multilingual text, literal control markers and mixed whitespace. Loading the native
table took 5.744 s. A four-token prompt took 0.0067 ms first and 0.0025/0.0031 ms median/p95.
The shared CPU text generation pipeline then matched the reference greedy token on a separate synthetic
checkpoint. It chose token 232 with an absolute log-probability error of 7.90e-7 against PyTorch.
The 101-call test used two-token prefill chunks and checked that every request produced the same token.
First request took 99.73 ms and warm median/p95 took 0.56/0.71 ms.

Both checkpoint configurations request the same packed FP8 main K/V layout. Each row holds 512 E4M3
codes and four F32 power-of-two scales. The Nano slot 5 subset above also ran with native 528-byte rows.
It matched all 9,216 reference outputs to 1.937e-7, kept the same top-k choices and was bit-identical
across batch and incremental calls. C# first call was 175.35 ms with 94.81/133.15 ms median/p95. The
PyTorch F32 reference projected with pre-expanded weights, then narrowed K/V to BF16 before FP8 cache
conversion. It took 27.30 ms first and 13.25/15.14 ms warm. These are CPU component timings.

Flash's original slot 0 GDP mixer matched all 16,896 C# outputs to the PyTorch F32 reference within
9.78e-9 (4.04e-7 relative L2). Prefill and incremental output were bit-identical. The input triggered
four instances of Flash's -20 log-decay floor. First call took 109.17 ms and warm repeats took
39.92/50.33 ms median/p95. PyTorch took 89.66 ms first and 89.39/94.74 ms warm.

## Complete Nano CPU generation

The CPU text service loads a local native checkpoint from its original indexed directory or an explicit
consolidated safetensors file. Keep the native `params.json` and `tekken.json` beside the single file.
Use the CPU device for the request. The tested path covers text decoding and separates native
`[THINK]` sections from answer text.

The i7-9700K run used two CPU workers and greedy sampling. An independent PyTorch F32 implementation
read the same original checkpoint and replayed the full prefix for each token. HartsyInference ran
incrementally through `TextService` with the official packed expert weights on disk.

| Prompt token IDs | Output token IDs | Decoded output | Indexed TTFT / decode / wall | Single file TTFT / decode / wall | PyTorch replay |
|---|---|---|---|---|---|
| `[1]` | `[1035]` | `#` | 12.329 s / — / 22.233 s | 40.624 s / — / 116.303 s | 119.301 s |
| `[1,21424]` | `[1266]` | Two newlines | 13.135 s / — / 13.138 s | 24.271 s / — / 24.274 s | 33.629 s |
| `[1,2599,9056,1398,10188,1460]` | `[13125,1046]` | ` Paris.` | 23.806 s / 9.246 s / 33.055 s | 59.727 s / 14.285 s / 74.014 s | 85.355 s / 55.949 s |

Both Engine layouts returned identical token IDs, decoded output and selected float32 log-probabilities.
The largest selected log-probability difference against PyTorch was 0.00024448 across four generated tokens.
The first request in each process includes model startup and service overhead of about 9.904 s indexed and
75.679 s consolidated. Peak working sets were 23.63 GB and 23.55 GB respectively. The indexed process
followed PyTorch's random accesses to the original shards. The consolidated process followed the new file's
write and sequential digest read-back. The timings have different file-cache histories and cannot isolate a
checkpoint layout effect.

The consolidation preserved all 60,861 tensor names, shapes, dtypes and payload lengths in a
63,290,618,935-byte file. The merge's read-back payload SHA-256 was
`4b756d3a67906edbb6d47bbd8a3549171f0823c3205987d204b28aea94741d46`.
The merge and digest read-back took 1,866.23 s on the local RAID volume.

## Remaining validation

Flash has trained component evidence for the GDP mixer and a selected routed expert. The full Flash
checkpoint still needs end-to-end generation. Its current resident CPU admission estimate at 4,097
positions and a 32-token prefill chunk is 60.25 GB before operating headroom. Nano vision, MTP, GPU
execution and comparison with the pinned upstream GPU runtime remain open.
