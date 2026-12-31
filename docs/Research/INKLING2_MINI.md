# Inkling 2 Mini

Upstream snapshot from 2026-12-31. See [quantization](INKLING2_QUANTS.md) and [verification](../Checklists/Parity/LLM.md#inkling-2-mini).

## Using the checkpoint

The Engine catalog entry `inkling-2-mini` pairs IQ4_NL with a Q8_0 image projector. For other quantizations,
pass a local `inkling2_loop` GGUF and put its `mmproj-*.gguf` in the same directory. Projectors must declare
`clip.vision.projector_type=inkling2v`. For native weights, pass the Hugging Face directory containing
`config.json`, tokenizer files, the index and model shard. Keep `chat_template.jinja` for the instruction model.
The native model includes the vision encoder.

```sh
dotnet HartsyInference.Cli.dll text "What is on the table?" --model-path /models/Inkling-2-Mini-IQ4_NL.gguf --image table.png --reasoning-effort low
dotnet HartsyInference.Cli.dll text "Explain the result" --model-path /models/Inkling-2-Mini --reasoning-effort 0.35
```

Use `ITextService` for requests. The lower-level loader is `Inkling2LanguageModel.Load(path, backend)`.
Its transformer implements `IGenerationModel`. For a tokenizer-only check, call `GgufLanguageModel.BuildTokenizer`
and `BuildTemplate` with the GGUF metadata. The embedded template selects typed message and content tokens.
The end of a message (200010) can precede an answer or another tool call. Only the end of sampling (200006)
terminates generation.

The default effort is high. The template maps none, minimal, low, medium, high, xhigh and max to
0, 0.1, 0.2, 0.7, 0.9, 0.99 and 0.99. Disabling thinking selects zero and hides reasoning from parsed
chat responses and streamed deltas. The model may still spend completion tokens on those messages.
Use `reasoning_effort` or `chat_template_kwargs.reasoning_effort` in chat completions and
`TextRequest.InklingReasoningEffort` for an exact native level. CLI and HTTP integer efforts are percentages
capped at 0.99. For example, `50` selects 0.5 while `low` selects 0.2. Model sampling defaults are temperature 1,
top-p 1, top-k 50 and min-p 0. Input parts preserve image order across user and tool turns.

For greedy speculative decoding, enable `--speculative-decode`, or send `speculative_decode: true`
with temperature 0 to the chat endpoint. A compatible `mtp.safetensors` with its configuration or a
`dspark-*.gguf` in the model directory supplies proposals. The target verifies each block. Without a draft
the pipeline uses prompt lookup. A custom pass count also uses prompt lookup because the trained draft
reads specific visit numbers.

## Architecture and formats

- Thinking Machines publishes [Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
  and [Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a)
  under Apache 2.0. Base has no chat template. The native index excludes the optional draft model.
- The [mainline GGUFs](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af)
  store 24 physical layers. Only the first 200058 of 201024 vocabulary rows participate in sampling.
  Older experimental layouts with different tensor names require re-export. Pick the mainline variant of a community repack.
- The [loop implementation](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/src/models/inkling2-loop.cpp)
  runs layers 0–5 once, 6–17 three times and 18–23 once. Each subsequent pass restarts at the prelude output.
  Four learned queries mix the previous pass's completed core blocks and terminal state. Low-rank gain and forget
  controllers separately update the query, key, value and feed-forward inputs. Only checkpoints with `loop.varying`
  allow `--loops` to change the pass count. Every visit has its own K/V and four convolution histories.
- [Attention and residuals](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/src/models/inkling2.cpp)
  use normalized block keys and values, query-dependent sinks, learned distance bias and no rotary embedding.
  Every sixth layer uses full attention with dynamic convolution taps, separate Q/K/V input norms and
  logarithmic position scaling after 8192 tokens. Full layers retain keys outside the bias table with zero bias.
  Local layers attend to the most recent 1024 tokens. Static taps are oldest first in GGUF. Dynamic taps start at lag zero.
- The [image encoder](https://github.com/ggml-org/llama.cpp/blob/08bf0f46550c84abdc97bd94e34c944899a69e69/tools/mtmd/models/inkling2v.cpp)
  uses 20-pixel patches and merges spatial groups of four into one 2304-wide language embedding.
  Apply the token RMS norm before image insertion. Never normalize the adapter features a second time.

## Execution limits

The eager executor uses one backend for projections and routed experts. Host code maintains recurrent state
and mixes residuals. CUDA can stage the active K/V rows for F32 distance-biased attention during prefill
with at least 64 new queries, 256 available positions and at most 32768 staged rows. Shorter calls, wider
histories and insufficient VRAM use host attention. Expert weights stay mapped and are decoded on demand.
For mapped GGUF banks, CUDA can pipeline transfers through up to three pinned host buffers of at most
6 MiB each. CPU execution on AVX2/FMA machines reads unit-scale IQ4_NL experts directly.
Plan for host memory and data transfers even when using GPU projections. There is no tensor parallel,
layer split, graph capture or continuous batching for this decoder. Long contexts allocate K/V pages as needed.
The advertised 1048576-token limit is the checkpoint setting. At three passes the eight full-attention visits alone
need 64 GiB of F32 K/V for a full context, with quadratic attention work during prefill.
