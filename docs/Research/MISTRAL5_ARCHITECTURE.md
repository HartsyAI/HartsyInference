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

Trained weights, host F32, i7-9700K. Compare each against PyTorch before attributing a
generation difference to routing. Timings depend on whether projections were expanded in advance.

On the i7-9700K, the F32 host path mapped both original expert-0 projections and their scale tensors from
checkpoint slot 12. Only the recorded byte ranges were downloaded. The input at column i was
((i modulo 31) minus 15) divided by 1024. An independent NumPy F64 implementation expanded both matrices first.
The maximum absolute output error was 2.713e-10 for Nano and 1.110e-10 for Flash. This verifies one selected expert
with real bytes and synthetic activations. It does not measure the reference FP8 CUDA model.

| Component | Comparison |
|---|---|
| Nano GDP mixer | 9216 values, max absolute 4.657e-9, relative L2 4.108e-7, bit-identical incremental and prefill |
| Nano GDP/dense block | 27648 outputs, max 1.669e-6, relative L2 4.796e-7 |
| Nano slot 5 NoPE MQA | top-k lowered to 2 selects [0], [0,1], [0,1]. Max 2.682e-7 vs dense negative control 0.12027 |
| Nano slot 5 shortcut MoE | 3072 outputs on ten selected MXFP4 experts, max 3.338e-6, relative L2 7.56e-7 |
| Flash slot 0 GDP mixer | 16896 outputs, max 9.78e-9, relative L2 4.04e-7. Four −20 decay clamps, identical prefill and incremental outputs |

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
