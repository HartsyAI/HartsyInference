# GLM-5.4 recurrent text layers

The CPU reference reads local safetensors and runs token IDs through embedding, the recurrent decoder and the
language head. A local CPU comparison used the published weights for one token through all 106 layer visits.
Generation with the full 282-shard checkpoint remains unverified.

## Using the Text service

For a complete local copy of the original Z.AI release, enable CPU loading explicitly. The example assumes
`directory` contains the unmodified `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
safetensors index and all 282 shards. Retain the release license with the files.

The Text service also accepts a local consolidated checkpoint. Keep the same JSON files. Replace the index and
all shards with exactly one `.safetensors` file under any filename. Keep `chat_template.jinja` or copy its exact
text into the string `__metadata__.chat_template` in that file. The service compares the UTF-8 bytes with the
published SHA-256 before rendering, so preserve line endings. A standalone template takes precedence.

Both layouts require all 118,980 tensors and 780,221,386,756 payload bytes. Preserve every name, dtype, shape
and raw tensor, including the vision weights and U8 scale bytes. The inventory digest covers those names,
dtypes and shapes in ordinal name order. For each tensor append the UTF-8 name and dtype, each terminated by
NUL, then its little-endian 32-bit rank and 64-bit dimensions. The SHA-256 from the pinned headers is
`5125c3168e7f7ca6e1e09043ba67d823dfbc6210bcdcee1e77a5362157704e5b`. The engine checks the validated header
ranges cover the entire payload. Verify the actual weight bytes separately before use.

For header-only validation, point `HARTSY_GLM54_INDEX` at the original index or `HARTSY_GLM54_SINGLE` at the
single file and run the matching `PinnedTextReleaseTests` integration check in the Engine tests.

```csharp
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

using InferenceEngine engine = new("cpu", new EngineOptions { Glm54StreamingBudgetBytes = 16L << 30 });
ModelSpec model = new() { Requested = directory, LocalPath = directory, Modality = Modality.Text };
TextRequest request = new()
{
    Device = "cpu",
    Messages = [new TextMessage { Role = TextRole.User, Content = "What is 2 + 3?" }],
    Temperature = 0,
    MaxTokens = 64,
};
TextResult result = await engine.Text.GenerateAsync(model, request);
```

The engine checks its estimated working set plus 4 GiB of headroom against both the supplied budget and free
RAM before replacing the previous model. It verifies the release metadata and total shard size. The budget is
an admission check. It cannot cap the operating system's cached file pages or guarantee adequate throughput.
The route uses the local byte-level BPE tokenizer, Jinja chat template and shared generation pipeline. The CPU
reference accepts 512 tokens total across prompt and generation, using at most 32 tokens per forward chunk.
It handles one generation at a time and rejects tools, images, video and multi-device placement.
The lower-level `GlmLoopTextModel.Load` also accepts compatible small checkpoints.

## Calling the CPU decoder

Supply a local Hugging Face directory containing `config.json` and either `model.safetensors` or
`model.safetensors.index.json` with all its shards. The call does not download anything.

```csharp
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.GlmLoop;

using GlmLoopTextDecoder decoder = GlmLoopTextDecoder.Open(directory, capacity: 128);
using Tensor prefill = decoder.Forward(promptTokenIds);
using Tensor next = decoder.Forward([chosenTokenId]);
decoder.Reset();
```

Here `promptTokenIds` is a nonempty array of integers from the model's tokenizer. Each call returns owned F32 logits
of shape [input length, vocabulary size]. Choose the next token from the last row before the next call. Consume a
single sequence at a time. Capacity covers prompt and generated tokens together. Use short chunks to limit
attention scores and logit buffers. Disposing the decoder releases its caches, weights and mappings.

## Memory and limitations

The loader pairs each E4M3 projection with its row-major `weight_scale_inv` grid of one E8M0 byte per 32 inputs.
The opt-in CPU path widens only a selected projection's scale grid. For the matrix product the existing CPU
block-linear operation also expands that weight to a temporary F32 matrix. The BF16 language head runs in windows
of 4,096 vocabulary rows. At width 6,144 the widened window takes 96 MiB, compared with about 3.54 GiB for a
single copy of all 154,880 rows. The operating system can retain mapped
pages and the indexers and all cache visits allocate sequence state. Memory depends on the chosen capacity and
working set. The layer caches also retain the per-head folded key/value projection in F32. At the published shape
those matrices alone occupy about 4.3 GiB. The decoder drops each layer's unfolded source after construction,
avoiding a second retained copy. This is a host reference with no GPU dispatch or latency guarantee.
Vision, speculative decoding, automatic downloads and a catalog entry remain out of scope.

## Sources and scope

- [Z.AI release](https://huggingface.co/zai-org/GLM-5.4/tree/e123c583d8cea643b7fec941d9b4b925a4ca4c2b)
  and [config](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json).
  The release has 282 safetensors files totalling 780,238,652,828 bytes.
  The 78 text layers, embedding, head, final norm and gates account for 58,798 keys plus
  58,266 scale keys. Headers from shards 1, 75 and 79 show BF16 embedding and head, E4M3 projections and
  rectangular U8 scale grids. The local diagnostic used shard 1 and selected tensors from other
  shards. The [custom licence](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE)
  has a notice requirement and special commercial terms for model-as-a-service providers above a revenue threshold.
- [Transformers proposed implementation](https://github.com/huggingface/transformers/blob/c9a275744daae829fea9af9917d3342a50f50fb3/src/transformers/models/glm_loop/modeling_glm_loop.py)
  in [PR 52355](https://github.com/huggingface/transformers/pull/52355), Apache 2.0. The numerical tests use direct
  PyTorch CPU operations and cover both small models and selected release tensors.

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

`GlmLoopRealLayerTests` needs `HARTSY_GLM54_DIRECTORY` pointing to the release config, tokenizer files,
chat template and `model-00001-of-00282.safetensors`. Its SHA-256 was
`40d178acf4ca7da4f2d360701af9412ed574cbbeb2d50c89928eeaccf84ee889`.
The question in the example above encoded to the same 20 IDs as Python Jinja2 and Hugging Face tokenizers.
A local F32 PyTorch 2.6 reference expanded each key and value and applied ordinary causal attention, since all
20 keys fit in the 2,048 index positions. The 20 × 6,144 residuals after layer 0 had maximum absolute error
1.20e-7 and mean absolute error 1.80e-9. The committed test checks the token IDs, a sample of the first and
last rows and the overall norm. This exercises real embedding lookup, dense attention and the feed-forward
path. A second check runs the original BF16 output head on one diagnostic row, with coordinate i set to
`(i % 17 - 8) / 32`. All 154,880 values differed from the PyTorch F32 reference by at most 2.99e-7. The test
covers a window boundary, the final short window and the output norm.

A separate local diagnostic used the single raw input `Hello` (ID 9703, position zero, no template). PyTorch 2.6
expanded the keys and values in F32. On the second visit to a layer it computed a two-key softmax over the earlier
and current representations. It fetched the eight routed experts selected at each step, retaining each layer's
earlier choices for reuse. The 46.92 GB fixture held only original tensors for this path, including 662 distinct
layer/expert pairs. A diagnostic weight source exposed the missing shapes but rejected any attempt to use an
unavailable expert. The C# decoder selected experts from its own hidden states. No router IDs were supplied to it.

The two CPU runs chose identical sets of eight experts at all 103 routed visits (824 selections) and returned
`ID 59 (one backslash)`. Across all 154,880 logits the maximum absolute difference was 8.583e-06 and the mean was
1.09e-06. The independent offline PyTorch replay reproduced its earlier logits bit for bit. This only tests the
first generated token. Position zero cannot verify longer-context sparse selection, chat or cache reuse across
generated tokens. The complete checkpoint loader was not exercised.

Treat these checks as local to the specified layers, input and expert selections.
For full-sequence tests, cover both passes through shared weights, the indexer and both
attention caches. Compare cache state on prefill and continuation separately. See [LLM status](../Checklists/MODEL_STATUS_LLM.md).
