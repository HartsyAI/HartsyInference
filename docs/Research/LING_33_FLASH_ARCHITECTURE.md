# Ling-3.3-flash decoder

The [MIT release](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c)
uses [BailingMoeV3VL](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/modeling_bailing_moe_v3_3.py).
Its [configuration](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/config.json)
specifies 72 layers at width 4096. The 53 shards store E4M3 projections with inverse scales per 128 × 128 block.
The router and small parameters retain floating-point storage.

| Component | Reuse and scope |
| --- | --- |
| 63 Kimi Delta Attention (KDA) layers | Shared causal convolution and channel-decay recurrence. Both forget and output gates use a direct projection. |
| First four layers | KDA plus dense 10240-wide SwiGLU. The first layer is checked against the release. |
| Remaining FFNs | Grouped sigmoid routing with a selection-only expert bias and 8 of 512 routed experts. The last eight layers cap the SiLU result and clamp the up projection. |
| Every eighth layer | MLA with a compressed sparse indexer, four-token weighted pooling and interleaved rotary encoding. The selector keeps incomplete trailing blocks. |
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

## Running a local text checkpoint

The independent CPU reference accepts token IDs and returns the last row of vocabulary logits. Point it at a
**complete** release directory with `config.json`, `model.safetensors.index.json` and all 53 original shards.
The published index totals 566,654,500,960 bytes of tensor data. The test subsets alone cannot generate text.
This example requests two greedy predictions from the same five-token prompt used in the layer test.

```csharp
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.ModelAssets.Checkpoints;

string root = args[0];
using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(root, "config.json")));
using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.Open(root);
using CpuBackend cpu = new();
using Ling33FlashTextDecoder decoder = new(cpu, checkpoint, config.RootElement, capacity: 32);
float[] logits = decoder.Forward([678, 7706, 300, 11406, 341]);
int first = Array.IndexOf(logits, logits.Max());
Console.WriteLine(first);
if (first is not (156892 or 156895))
{
    logits = decoder.Forward([first]);
    Console.WriteLine(Array.IndexOf(logits, logits.Max()));
}
```

Each instance serves one unpadded sequence. Call `Reset()` before a new prompt. The decoder expands each layer
to F32 on demand, reads the selected experts and the shared expert, then releases the projections. It keeps
the causal and latent caches. This limits resident weights but repeats weight reads for each decode step.
The BF16 vocabulary head is projected in chunks of 2,048 rows. Keep the checkpoint open throughout decoding.

The three-layer fixture exercises a dense KDA layer, routed KDA layer, routed MLA layer, BF16 embeddings and
vocabulary projection across the chunk boundary, comparing prefill with incremental decoding. The [BOS check](#reproducing-the-bos-check)
uses all 72 text layers with a routed subset. The direct decoder consumes text IDs.
Image/video inputs, padded batches, tools, GPU execution and Swarm integration are unsupported.
Million-token context and long-run numerical stability are unverified.

## Opting in through the engine

The local text service also accepts a full release directory. The path is disabled by default. An explicit host
budget enables it for that engine instance. The engine checks the lesser of that budget and available physical
RAM against a 9.57 GiB working estimate including 4 GiB of headroom. This is a load check, not a hard limit
on filesystem cache or process memory. The example below sets a 12 GiB budget. This route limits the prompt
plus generation to 2,048 tokens.

```csharp
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

string root = args[0];
using InferenceEngine engine = new("cpu", new EngineOptions { Ling33FlashStreamingBudgetBytes = 12L << 30 });
ModelSpec model = new() { Requested = root, Modality = Modality.Text, LocalPath = root };
TextRequest request = new()
{
    Device = "cpu",
    Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
    EnableThinking = false,
    Temperature = 0,
    MaxTokens = 8,
};
TextResult response = await engine.Text.GenerateAsync(model, request);
Console.WriteLine(response.Text);
```

Use the unmodified `config.json`, `model.safetensors.index.json`, `tokenizer.json` and `chat_template.jinja`
from the pinned release. The service checks their SHA-256 digests and checks all 53 shard names and aggregate
file length (566,681,940,319 bytes). It does not hash every byte of the weights. The model, tokenizer and template
must open before the old model is evicted. Nothing is downloaded by this route.

For a consolidated local copy, keep the original config and tokenizer. Replace the index and shards with
a single `.safetensors` file of any name. Keep `chat_template.jinja` or embed the same text in
`__metadata__.chat_template`. The standalone file takes precedence. Both forms must match the original
template's SHA-256, including line endings. Retain the license and verify weight file contents separately.

Both layouts must contain all 211,321 tensors and exactly 566,654,500,960 payload bytes. The
[inventory digest](GLM54_ARCHITECTURE.md#using-the-text-service) from the pinned release headers is
`bfecdadd56fba93190ee4bbbbfffe37d368432b8b226e26e4c108ac9a11ddbfe`. Preserve every tensor, including the
vision weights and inverse scales. The service checks the complete inventory before mapping any weights.

Point `HARTSY_LING33_INDEX` at the original index or `HARTSY_LING33_SINGLE` at the consolidated file to run
the corresponding header-only `PinnedTextReleaseTests` integration check in the Engine tests.

The official tokenizer and template matched Python's token IDs for the user message “Hello” with thinking
enabled and disabled. The test also checks NFC and Chinese. The generation adapter is tested on a tiny
hybrid checkpoint. No full-release chat response or sustained throughput measurement is available. Loading a
single response can read tens of gigabytes for each generated token. Use this CPU path for validation.

## Reproducing sparse tests

The same source directory and Python environment used for layer 0 can produce the sparse fixtures offline.
Supply shard 1 or a local file containing all `model.layers.7.attention.*` and `model.layers.4.mlp.gate.*` tensors.
For `$expertSlice`, use a safetensors file containing `model.layers.4.mlp.shared_experts.*` and
`model.layers.4.mlp.experts.<id>.*` for IDs 40, 43, 109, 211, 335, 341, 358 and 378. Include inverse scales.
The release stores those projections across the first three shards. The fixture repeats the five real
embedding rows to produce thirteen inputs, so these tests isolate the sublayers rather than reconstructing
earlier layers' activations.

```powershell
python tests/python-reference/ling33_flash/sparse.py --sources $sources --shard $sparseSlice --experts $expertSlice --inputs $env:LING33_INPUT_F32 --out $sparseOut
$env:LING33_CONFIG = $configPath
$env:LING33_SPARSE = $sparseSlice
$env:LING33_EXPERTS = $expertSlice
$env:LING33_SPARSE_INPUT = Join-Path $sparseOut sparse-input.f32
dotnet test tests/HartsyInference.LLM.Tests -c Release --filter FullyQualifiedName~Ling33Flash.SparseLayerTests --logger 'console;verbosity=detailed'
```

The attention and gate slice was 97,542,768 bytes. The FFN slice was 141,599,128 bytes.
All 104 expert IDs matched after sorting within each row, with maximum absolute weight error 5.97e-8.
The first row's combined routed and shared expert output differed by at most 4.08e-10. Both attention budgets
matched within 4.77e-6 across all 53,248 values in single and split calls (5 + 5 + 3).

## Reproducing the BOS check

This test checks one next-token prediction from the [official BOS ID](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/generation_config.json)
156891. The PyTorch reference chooses eight experts per routed FFN. Only
the weights used by this prediction are needed, plus the full embedding matrix to retain its original shape.
The C# decoder must choose those same experts on its own. Selecting a missing expert fails the test.
Compare all 157,184 logits at the same tolerances as layer 0 and require an identical greedy next token.

Use the same source directory with the release `config.json` added. For each local safetensors file below, keep
the original names, dtypes, shapes and all associated inverse scales.

| File in `$tensors` | Contents |
| --- | --- |
| `input.safetensors` | `model.word_embeddings.weight` |
| `layer-00.safetensors` through `layer-71.safetensors` | `model.layers.<i>.*` except `mlp.experts.*` |
| `routed-04.safetensors` through `routed-71.safetensors` | The [eight selected IDs](../../tests/python-reference/ling33_flash/bos-routes.json) in `model.layers.<i>.mlp.experts.<id>.*` per layer |
| `output.safetensors` | `model.norm.weight` and `lm_head.weight` |

Supply an empty output directory. The reference writes raw little-endian F32 logits and the expert IDs per
layer. The C# run reads only local files, and writes raw logits when `LING33_ARTIFACTS` is set.

```powershell
python tests/python-reference/ling33_flash/bos.py --sources $sources --tensors $tensors --out $bosOut
$env:LING33_CONFIG = Join-Path $sources config.json
$env:LING33_BOS_INPUT = Join-Path $tensors input.safetensors
$env:LING33_BOS_REFERENCE = Join-Path $bosOut bos.f32
$env:LING33_ARTIFACTS = $bosOut
dotnet test tests/HartsyInference.LLM.Tests -c Release --filter FullyQualifiedName~Ling33Flash.BosTests --logger 'console;verbosity=detailed'
```

The partial directory is suitable only for the direct decoder test. It cannot stand in for the full checkpoint
in the engine service.

The measured subset contained 5,356 native tensors from all 53 shards. This covered 63 KDA layers, 9 MLA
layers, every shared expert and 544 of the 34,816 routed experts. Local safetensors files occupied
26,568,499,896 bytes. The pinned byte ranges were checked against the release revision, shard LFS digests
reported by the server, lengths and offsets. SHA-256 hashes were recorded for each extracted tensor.
Whole-shard digests cannot be independently verified from a subset.

Both paths selected token 2 (`#`) with no chat role, prompt text or sampling seed. The ten highest token IDs
were identical in order. Over the vocabulary the maximum absolute difference was 1.24e-5, mean absolute
difference 1.76e-6 or less, and cosine similarity 0.999999999999.

| CPU path | Top logit | Two-thread elapsed, same local subset |
| --- | ---: | --- |
| Hartsy F32 | 12.7432699 | 3.808 s to open and 508.095 s to run one token |
| PyTorch F32 | 12.7432728 | 397.465 s to open and run one token |

The .NET test host peaked at 25,142,358,016 bytes including mapped pages. The logical weight reads for this
one token totaled 25,280,196,224 bytes, including just one row of the embedding matrix. Host storage was
shared with other transfers. Filesystem cache, competing I/O and cold starts were uncontrolled. This check
does not establish full-checkpoint loading, conversational quality, sustained decode speed, vision support
or memory use with longer sequences.

Raw F32 logits had SHA-256 digests
`e5fdc0fd88167433d01ba92f2267330da730eb38df850fabc68c0d61bf08fbb5` (Hartsy) and
`86c6abc2dd0c112e27fcec72a12447cc219623c19156c7f7cc04c11ff5d46b5a` (PyTorch).
