using System.Text.Json;
using System.Text.Json.Serialization;

namespace HartsyInference.API;

/// <summary>OpenAI-compatible request/response DTOs. Field names use snake_case via attributes to match the OpenAI Images / error wire format so the official client SDKs interoperate.</summary>
public sealed class ImageGenerationRequest
{
    /// <summary>Optional engine controls for this request.</summary>
    [JsonPropertyName("hartsy")] public HartsyRequestOptions? Hartsy { get; set; }

    /// <summary>Text prompt.</summary>
    [JsonPropertyName("prompt")] public string Prompt { get; set; } = "";

    /// <summary>Model id (must already be loaded via <c>/v1/models/load</c> or <c>/v1/models/pull</c>).</summary>
    [JsonPropertyName("model")] public string? Model { get; set; }

    /// <summary>Negative prompt (HartsyInference extension).</summary>
    [JsonPropertyName("negative_prompt")] public string? NegativePrompt { get; set; }

    /// <summary>Image size "WxH" (e.g. "1024x1024").</summary>
    [JsonPropertyName("size")] public string? Size { get; set; }

    /// <summary>Number of images to generate.</summary>
    [JsonPropertyName("n")] public int N { get; set; } = 1;

    /// <summary>Denoise steps (HartsyInference extension); omitted uses the model family's recommended count.</summary>
    [JsonPropertyName("steps")] public int? Steps { get; set; }

    /// <summary>Guidance scale (HartsyInference extension); omitted uses the model family's recommended scale.</summary>
    [JsonPropertyName("cfg_scale")] public float? CfgScale { get; set; }

    /// <summary>Seed (-1 = random).</summary>
    [JsonPropertyName("seed")] public long Seed { get; set; } = -1;

    /// <summary>CLIP skip (HartsyInference extension).</summary>
    [JsonPropertyName("clip_skip")] public int? ClipSkip { get; set; }

    /// <summary>Response format: "b64_json" (only supported value; "url" is not, since the server is stateless).</summary>
    [JsonPropertyName("response_format")] public string ResponseFormat { get; set; } = "b64_json";
}

/// <summary>One generated image (base64 PNG).</summary>
public sealed class ImageData
{
    [JsonPropertyName("b64_json")] public required string B64Json { get; init; }
}

/// <summary>OpenAI images response envelope.</summary>
public sealed class ImageGenerationResponse
{
    [JsonPropertyName("created")] public required long Created { get; init; }
    [JsonPropertyName("data")] public required IReadOnlyList<ImageData> Data { get; init; }
}

/// <summary>One entry in the models list.</summary>
public sealed class ModelEntry
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("object")] public string Object => "model";

    /// <summary>Unix seconds. OpenAI's schema expects a real per-model creation date; this catalog doesn't track one, so it reports the server process's start time instead (same value for every entry, every request) — cosmetic schema-shape compliance, not a real timestamp claim.</summary>
    [JsonPropertyName("created")] public required long Created { get; init; }
    [JsonPropertyName("owned_by")] public string OwnedBy => "hartsyinference";

    /// <summary>What a text model can do beyond chat. Omitted for the other modalities.</summary>
    [JsonPropertyName("capabilities")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilitiesDto? Capabilities { get; init; }
}

/// <summary>OpenAI models list envelope.</summary>
public sealed class ModelListResponse
{
    [JsonPropertyName("object")] public string Object => "list";
    [JsonPropertyName("data")] public required IReadOnlyList<ModelEntry> Data { get; init; }
}

/// <summary>Request to load/pull a model.</summary>
public sealed class ModelLoadRequest
{
    /// <summary>Local path or HuggingFace repo id.</summary>
    [JsonPropertyName("model")] public string Model { get; set; } = "";
}

/// <summary>One chat message, OpenAI wire shape.</summary>
public sealed class ChatMessageDto
{
    [JsonPropertyName("role")] public string Role { get; set; } = "user";

    /// <summary>Null when this message carries only <see cref="ToolCalls"/> (OpenAI sets content null on an assistant turn whose <c>finish_reason</c> is <c>tool_calls</c>). A plain string, or an array of content parts (<c>text</c>, <c>image_url</c>) on input.</summary>
    [JsonPropertyName("content")] public ChatMessageContent? Content { get; set; } = "";

    /// <summary>The model's reasoning for an assistant turn, sent back in a conversation (OpenAI-style <c>reasoning_content</c>).</summary>
    [JsonPropertyName("reasoning_content")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ReasoningContent { get; set; }

    /// <summary>Populated on an assistant message that invoked one or more tools.</summary>
    [JsonPropertyName("tool_calls")] public List<ChatToolCallDto>? ToolCalls { get; set; }

    /// <summary>On a <c>tool</c> message: the id of the assistant tool call this result answers.</summary>
    [JsonPropertyName("tool_call_id")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ToolCallId { get; set; }

    /// <summary>Optional participant / tool name.</summary>
    [JsonPropertyName("name")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Name { get; set; }
}

/// <summary>One tool definition a client may offer the model, OpenAI wire shape. Only <c>"type":"function"</c> is recognized (OpenAI has no other tool type today).</summary>
public sealed class ChatToolDto
{
    [JsonPropertyName("type")] public string Type { get; set; } = "function";
    [JsonPropertyName("function")] public required ChatToolFunctionDto Function { get; set; }
}

public sealed class ChatToolFunctionDto
{
    [JsonPropertyName("name")] public required string Name { get; set; }
    [JsonPropertyName("description")] public string Description { get; set; } = "";

    /// <summary>Raw JSON-schema object for the tool's arguments — kept as a <see cref="JsonElement"/> and re-serialized to a string for the native <c>ToolDefinition.JsonSchema</c>, not parsed/validated here.</summary>
    [JsonPropertyName("parameters")] public JsonElement Parameters { get; set; }
}

/// <summary>A tool call the model emitted, OpenAI wire shape.</summary>
public sealed class ChatToolCallDto
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("type")] public string Type => "function";
    [JsonPropertyName("index")] public int? Index { get; init; }
    [JsonPropertyName("function")] public required ChatToolCallFunctionDto Function { get; init; }
}

public sealed class ChatToolCallFunctionDto
{
    [JsonPropertyName("name")] public string? Name { get; init; }
    [JsonPropertyName("arguments")] public string? Arguments { get; init; }
}

/// <summary>OpenAI chat-completions request. Sampling fields beyond temperature/top_p/max_tokens are HartsyInference extensions (top_k, min_p, repetition_penalty, seed), matching what <c>SamplingOptions</c> supports.</summary>
public sealed class ChatCompletionRequest
{
    /// <summary>Optional engine controls for this request.</summary>
    [JsonPropertyName("hartsy")] public HartsyRequestOptions? Hartsy { get; set; }

    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("messages")] public List<ChatMessageDto> Messages { get; set; } = [];
    [JsonPropertyName("stream")] public bool Stream { get; set; }
    /// <summary>The reply's token limit (default 4096). A reply the limit cuts while the model writes a tool call comes back with that
    /// call's text, from
    /// its <c>&lt;tool_call&gt;</c> marker on, as the end of <c>content</c> (never as a partial call), its <c>finish_reason</c> unchanged
    /// (<c>length</c>,
    /// or <c>tool_calls</c> when earlier calls completed) and <c>timings.tool_call_truncated</c> set. Agents that write whole files in one
    /// call need a
    /// larger limit (16384 is a good start).</summary>
    [JsonPropertyName("max_tokens")] public int? MaxTokens { get; set; }
    /// <summary>OpenAI's current name for <c>max_tokens</c>, which its SDKs send; <c>max_tokens</c> wins when both are set.</summary>
    [JsonPropertyName("max_completion_tokens")] public int? MaxCompletionTokens { get; set; }
    /// <summary>OpenAI's stop sequences: a string or up to four strings. Generation ends when one appears in the answer, which is cut
    /// before it.</summary>
    [JsonPropertyName("stop")] public JsonElement? Stop { get; set; }
    /// <summary>OpenAI's choice count. The engine answers one, so any other value is refused.</summary>
    [JsonPropertyName("n")] public int? N { get; set; }
    /// <summary>OpenAI's per-token logit offsets. The engine takes none, so a non-empty object is refused.</summary>
    [JsonPropertyName("logit_bias")] public JsonElement? LogitBias { get; set; }
    /// <summary>OpenAI's log-probability switch. The chat route reports none, so <c>true</c> is refused.</summary>
    [JsonPropertyName("logprobs")] public bool? Logprobs { get; set; }
    [JsonPropertyName("temperature")] public float? Temperature { get; set; }
    [JsonPropertyName("top_p")] public float? TopP { get; set; }
    [JsonPropertyName("top_k")] public int? TopK { get; set; }
    [JsonPropertyName("min_p")] public float? MinP { get; set; }
    [JsonPropertyName("repetition_penalty")] public float? RepetitionPenalty { get; set; }
    /// <summary>OpenAI's <c>presence_penalty</c>, with llama.cpp's meaning: subtracted once from the logit of each token already
    /// generated within <c>repeat_last_n</c>.</summary>
    [JsonPropertyName("presence_penalty")] public float? PresencePenalty { get; set; }
    /// <summary>OpenAI's <c>frequency_penalty</c>, with llama.cpp's meaning: subtracted from a token's logit once per time it was
    /// generated within <c>repeat_last_n</c>.</summary>
    [JsonPropertyName("frequency_penalty")] public float? FrequencyPenalty { get; set; }
    /// <summary>llama.cpp-server's <c>repeat_last_n</c>: how many of the latest generated tokens the repetition, presence and frequency
    /// penalties see; negative is all, 0 turns them off.</summary>
    [JsonPropertyName("repeat_last_n")] public int? RepeatLastN { get; set; }
    /// <summary>OpenAI JSON-mode: <c>{"type":"json_object"}</c> forces every generated token to keep the output syntactically valid JSON (see <c>JsonGrammarStep</c>). Only <c>json_object</c> is supported — the richer <c>json_schema</c> mode (constraining to a specific schema, not just "valid JSON") is a separate, larger feature and is rejected with a clear error rather than silently ignored.</summary>
    [JsonPropertyName("response_format")] public ResponseFormatDto? ResponseFormat { get; set; }
    [JsonPropertyName("seed")] public ulong? Seed { get; set; }

    /// <summary>OpenAI <c>stream_options</c>. <c>include_usage</c> asks a streamed reply to end with a usage frame before <c>[DONE]</c>.</summary>
    [JsonPropertyName("stream_options")] public ChatStreamOptionsDto? StreamOptions { get; set; }

    /// <summary>Named or numeric reasoning effort. Inkling 2 also accepts none, minimal, medium, xhigh and levels in [0, 0.99].</summary>
    [JsonPropertyName("reasoning_effort")] public JsonElement? ReasoningEffort { get; set; }

    /// <summary>Requests draft verification on eligible models with greedy sampling (temperature zero).</summary>
    [JsonPropertyName("speculative_decode")] public bool? SpeculativeDecode { get; set; }

    /// <summary>Passes of the recurrent block for a looped model (Dory: 1 to 4); omitted takes the checkpoint's default. Ignored by other models.</summary>
    [JsonPropertyName("loops")] public int? Loops { get; set; }

    /// <summary>OpenAI-style <c>thinking</c>: <c>{"type": "enabled"}</c> or <c>{"type": "disabled"}</c> selects the model's reasoning mode.</summary>
    [JsonPropertyName("thinking")] public ChatThinkingDto? Thinking { get; set; }

    /// <summary>llama.cpp-style template switches, used when the corresponding top-level fields are absent.</summary>
    [JsonPropertyName("chat_template_kwargs")] public ChatTemplateKwargsDto? ChatTemplateKwargs { get; set; }

    /// <summary>The caller's own user identifier. It is carried on the native request and not used by the engine yet; it does not choose the tenant.</summary>
    [JsonPropertyName("user")] public string? User { get; set; }

    /// <summary>OpenAI-style queue priority: <c>low</c>, <c>normal</c> or <c>high</c>. It matters only when the server is busy.</summary>
    [JsonPropertyName("priority")] public string? Priority { get; set; }

    /// <summary>Tools the model may call. Passed through to the native <c>TextRequest.Tools</c> unmodified (name/description/JSON-schema). What exists natively is plumbing: the schemas render into the prompt through the chat template, the <c>&lt;tool_call&gt;</c> sentinel grammar is armed, and an <c>ITextStreamFilter</c> seam can emit parsed calls. The parsers themselves live in the separate Tools package; without one installed no call is parsed.</summary>
    [JsonPropertyName("tools")] public List<ChatToolDto>? Tools { get; set; }

    /// <summary>OpenAI's <c>tool_choice</c>: either a bare string (<c>"none"</c>/<c>"auto"</c>/<c>"required"</c>) or
    /// <c>{"type":"function","function":{"name":...}}</c> to force one specific tool. Kept as a raw <see cref="JsonElement"/> and parsed
    /// in <c>CompatEndpoints.ToTextRequest</c> rather than a custom converter, since it's one call site. <c>"required"</c> (call SOME
    /// tool, model's choice) has no native equivalent — <c>ForceToolId</c> forces one *specific* tool — so it is refused with a 400
    /// rather than run as <c>"auto"</c>.</summary>
    [JsonPropertyName("tool_choice")] public JsonElement? ToolChoice { get; set; }
}

/// <summary>OpenAI <c>response_format</c> object. Only <c>"type":"json_object"</c> is recognized.</summary>
public sealed class ResponseFormatDto
{
    [JsonPropertyName("type")] public string Type { get; set; } = "text";
}

/// <summary>Non-streaming chat-completion response, OpenAI wire shape.</summary>
public sealed class ChatCompletionResponse
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("object")] public string Object => "chat.completion";
    [JsonPropertyName("created")] public required long Created { get; init; }
    [JsonPropertyName("model")] public required string Model { get; init; }
    [JsonPropertyName("choices")] public required IReadOnlyList<ChatCompletionChoice> Choices { get; init; }
    [JsonPropertyName("usage")] public required ChatUsage Usage { get; init; }

    /// <summary>llama.cpp-style timings (the names llama-server and Strata's server emit). Present on non-streaming replies.</summary>
    [JsonPropertyName("timings"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ChatTimings? Timings { get; init; }

    /// <summary>The model's reply as written and what cleaning it left out, for a model whose reply is cleaned before it is returned (image to SVG). Absent otherwise.</summary>
    [JsonPropertyName("hartsy_reply"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public HartsyReplyDto? HartsyReply { get; init; }
}

/// <summary>The reply as the model wrote it beside the cleaned <c>content</c>, and the lines naming what the cleaning removed or changed.</summary>
public sealed class HartsyReplyDto
{
    [JsonPropertyName("raw_text"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? RawText { get; init; }
    [JsonPropertyName("removed")] public required IReadOnlyList<string> Removed { get; init; }

    /// <summary>The DTO for a result, or null when the reply was returned as written.</summary>
    public static HartsyReplyDto? From(string? rawText, IReadOnlyList<string>? removed) =>
        rawText is null && removed is not { Count: > 0 } ? null : new HartsyReplyDto { RawText = rawText, Removed = removed ?? [] };
}

public sealed class ChatCompletionChoice
{
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("message")] public required ChatMessageDto Message { get; init; }
    /// <summary><c>stop</c>, <c>length</c> (the token limit) or <c>tool_calls</c>. A <c>length</c> reply cut inside a tool call carries
    /// that call's text
    /// in <c>content</c> and <c>timings.tool_call_truncated</c> (see <see cref="ChatCompletionRequest.MaxTokens"/>).</summary>
    [JsonPropertyName("finish_reason")] public required string FinishReason { get; init; }
}

public sealed class ChatUsage
{
    [JsonPropertyName("prompt_tokens")] public required int PromptTokens { get; init; }
    [JsonPropertyName("completion_tokens")] public required int CompletionTokens { get; init; }
    [JsonPropertyName("total_tokens")] public int TotalTokens => PromptTokens + CompletionTokens;

    /// <summary>OpenAI's <c>prompt_tokens_details.cached_tokens</c>: prompt tokens a reused prefix supplied.</summary>
    [JsonPropertyName("prompt_tokens_details")] public ChatPromptTokensDetails? PromptTokensDetails { get; init; }

    /// <summary>The usage of <paramref name="usage"/>, its cached prompt tokens included.</summary>
    internal static ChatUsage From(Engine.Requests.TextUsage usage) => new()
    {
        PromptTokens = usage.PromptTokens,
        CompletionTokens = usage.CompletionTokens,
        PromptTokensDetails = new ChatPromptTokensDetails { CachedTokens = usage.CachedPromptTokens },
    };
}

/// <summary>OpenAI's breakdown of the prompt tokens.</summary>
public sealed class ChatPromptTokensDetails
{
    [JsonPropertyName("cached_tokens")] public int CachedTokens { get; init; }
}

/// <summary>Per-request timings in the llama.cpp names. Prefill covers the prompt up to the first token and decode covers
/// the tokens after it; speeds are tokens per second. A zero or unset duration reports a zero speed, never infinity.</summary>
public sealed class ChatTimings
{
    [JsonPropertyName("prompt_n")] public required int PromptN { get; init; }
    [JsonPropertyName("prompt_ms")] public required double PromptMs { get; init; }
    [JsonPropertyName("prompt_per_second")] public required double PromptPerSecond { get; init; }
    [JsonPropertyName("predicted_n")] public required int PredictedN { get; init; }
    [JsonPropertyName("predicted_ms")] public required double PredictedMs { get; init; }
    [JsonPropertyName("predicted_per_second")] public required double PredictedPerSecond { get; init; }

    /// <summary><c>true</c> when the reply ended inside a tool call that never closed: that call came back as the end of <c>content</c>, not as a
    /// call. Absent otherwise. Not a llama.cpp field.</summary>
    [JsonPropertyName("tool_call_truncated"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ToolCallTruncated { get; init; }

    /// <summary>The timings of <paramref name="usage"/>, whose rates are the ones the CLI and the log print: <c>prompt_n</c> is the prompt tokens
    /// the prefill ran (a reused prefix left out, as llama.cpp counts it), <c>prompt_ms</c> the time to first token on the model.</summary>
    public static ChatTimings From(Engine.Requests.TextUsage usage) => new()
    {
        PromptN = usage.EvaluatedPromptTokens,
        PromptMs = usage.PrefillMilliseconds,
        PromptPerSecond = usage.PromptTokensPerSecond,
        PredictedN = usage.CompletionTokens,
        PredictedMs = usage.DecodeMilliseconds,
        PredictedPerSecond = usage.DecodeTokensPerSecond,
        ToolCallTruncated = usage.ToolCallTruncated ? true : null,
    };
}

/// <summary>Chat-template options from llama.cpp-style clients, used when the top-level switches are absent.</summary>
public sealed class ChatTemplateKwargsDto
{
    [JsonPropertyName("enable_thinking")] public bool? EnableThinking { get; set; }
    [JsonPropertyName("reasoning_effort")] public JsonElement? ReasoningEffort { get; set; }
}

/// <summary>One SSE chunk for streaming chat completions (<c>chat.completion.chunk</c>), OpenAI wire shape.</summary>
public sealed class ChatCompletionChunk
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("object")] public string Object => "chat.completion.chunk";
    [JsonPropertyName("created")] public required long Created { get; init; }
    [JsonPropertyName("model")] public required string Model { get; init; }
    [JsonPropertyName("choices")] public required IReadOnlyList<ChatCompletionChunkChoice> Choices { get; init; }

    /// <summary>Set only on the final usage frame of a stream that asked for <c>stream_options.include_usage</c>; that frame's <c>choices</c> is empty.</summary>
    [JsonPropertyName("usage")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ChatUsage? Usage { get; init; }

    /// <summary>llama.cpp-style timings (<c>prompt_ms</c> is the time to first token): on the finish frame of every stream, and on the usage frame.</summary>
    [JsonPropertyName("timings"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ChatTimings? Timings { get; init; }
}

public sealed class ChatCompletionChunkChoice
{
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("delta")] public required ChatCompletionDelta Delta { get; init; }
    [JsonPropertyName("finish_reason")] public string? FinishReason { get; init; }
}

public sealed class ChatCompletionDelta
{
    [JsonPropertyName("role")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Role { get; init; }
    [JsonPropertyName("content")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Content { get; init; }
    [JsonPropertyName("reasoning_content")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ReasoningContent { get; init; }
    [JsonPropertyName("tool_calls")] [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public List<ChatToolCallDeltaDto>? ToolCalls { get; init; }
}

/// <summary>OpenAI text-to-speech request. <c>voice</c> is passed straight through as the engine's built-in voice name (e.g. a Kokoro voice pack) rather than mapped from OpenAI's fixed voice enum (alloy/echo/fable/onyx/nova/shimmer) — those names don't correspond to anything this engine ships, so pass a real voice name from the target model's own catalog instead. <c>response_format</c> only accepts <c>"wav"</c> (the default, also used when omitted): <c>AudioResult.Data</c> is always a pre-encoded WAV container — there's no mp3/opus/aac encoder to produce anything else, so an unsupported format is rejected with a clear 400 rather than silently returning WAV bytes mislabeled as something else.</summary>
public sealed class SpeechGenerationRequest
{
    [JsonPropertyName("hartsy")] public HartsyRequestOptions? Hartsy { get; set; }
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("input")] public string Input { get; set; } = "";
    [JsonPropertyName("voice")] public string? Voice { get; set; }
    [JsonPropertyName("speed")] public double? Speed { get; set; }
    [JsonPropertyName("response_format")] public string ResponseFormat { get; set; } = "wav";
}

/// <summary>OpenAI embeddings request. <c>input</c> is kept as a raw <see cref="JsonElement"/> since OpenAI accepts either a single string or an array of strings — parsed in <c>CompatEndpoints</c> rather than a custom converter, since it's one call site. <c>encoding_format</c> only supports <c>"float"</c> (the default); OpenAI's <c>"base64"</c> option isn't implemented, so it's rejected rather than silently returning float arrays under a base64-shaped request. A <c>dimensions</c> request that doesn't match the model's real output width is rejected too — no truncation, since Matryoshka-style truncate-and-renormalize correctness hasn't been verified for the embedding models this engine actually ships.</summary>
public sealed class EmbeddingsRequest
{
    [JsonPropertyName("hartsy")] public HartsyRequestOptions? Hartsy { get; set; }
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("input")] public JsonElement Input { get; set; }
    [JsonPropertyName("encoding_format")] public string EncodingFormat { get; set; } = "float";
    [JsonPropertyName("dimensions")] public int? Dimensions { get; set; }
}

/// <summary>OpenAI embeddings response envelope.</summary>
public sealed class EmbeddingsResponse
{
    [JsonPropertyName("object")] public string Object => "list";
    [JsonPropertyName("data")] public required IReadOnlyList<EmbeddingDataDto> Data { get; init; }
    [JsonPropertyName("model")] public required string Model { get; init; }
    [JsonPropertyName("usage")] public required EmbeddingsUsage Usage { get; init; }
}

/// <summary>One embedding vector, OpenAI wire shape.</summary>
public sealed class EmbeddingDataDto
{
    [JsonPropertyName("object")] public string Object => "embedding";
    [JsonPropertyName("embedding")] public required float[] Embedding { get; init; }
    [JsonPropertyName("index")] public required int Index { get; init; }
}

/// <summary>Real token counts from the same tokenize pass that produced the vectors — not an estimate.</summary>
public sealed class EmbeddingsUsage
{
    [JsonPropertyName("prompt_tokens")] public required int PromptTokens { get; init; }
    [JsonPropertyName("total_tokens")] public required int TotalTokens { get; init; }
}

/// <summary>OpenAI error envelope.</summary>
public sealed class OpenAiError
{
    [JsonPropertyName("error")] public required OpenAiErrorBody Error { get; init; }

    public static OpenAiError Make(string message, string type) =>
        new() { Error = new OpenAiErrorBody { Message = message, Type = type } };
}

/// <summary>OpenAI error body.</summary>
public sealed class OpenAiErrorBody
{
    [JsonPropertyName("message")] public required string Message { get; init; }
    [JsonPropertyName("type")] public required string Type { get; init; }
}
