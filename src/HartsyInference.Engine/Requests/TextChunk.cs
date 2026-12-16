using System.Text.Json.Serialization;

namespace HartsyInference.Engine.Requests;

/// <summary>One streamed event from text generation. <see cref="Kind"/> selects which payload is meaningful: <see cref="Text"/> for Chunk/Result/Status/Reasoning/ToolCallDelta arguments, <see cref="Stop"/> for StopReason, <see cref="ToolCall"/> for NativeToolCall.</summary>
public sealed record TextChunk
{
    /// <summary>The event kind.</summary>
    public required TextChunkKind Kind { get; init; }

    /// <summary>Text payload (incremental for Chunk, full for Result, status string for Status); null otherwise.</summary>
    public string? Text { get; init; }

    /// <summary>With <see cref="TextChunkKind.Result"/>: the model's reply as written, when <see cref="Text"/> is that reply cleaned; null otherwise.</summary>
    public string? RawText { get; init; }

    /// <summary>With <see cref="TextChunkKind.Result"/>: what the cleaning left out of <see cref="Text"/> or did to it; null or empty when it changed nothing.</summary>
    public IReadOnlyList<string>? Removed { get; init; }

    /// <summary>Stop reason, set when <see cref="Kind"/> is <see cref="TextChunkKind.StopReason"/>.</summary>
    public StopReason? Stop { get; init; }

    /// <summary>Tool call, set when <see cref="Kind"/> is <see cref="TextChunkKind.NativeToolCall"/>.</summary>
    public NativeToolCall? ToolCall { get; init; }

    /// <summary>Zero-based position of the tool call this chunk belongs to, set for <see cref="TextChunkKind.ToolCallDelta"/> and <see cref="TextChunkKind.NativeToolCall"/>.</summary>
    public int? ToolCallIndex { get; init; }

    /// <summary>Progress details, set with <see cref="TextChunkKind.Status"/> when the backend reports them.</summary>
    public TextStatus? Status { get; init; }

    /// <summary>Token accounting, set when <see cref="Kind"/> is <see cref="TextChunkKind.Usage"/>.</summary>
    public TextUsage? Usage { get; init; }

    /// <summary>The exception behind an <see cref="StopReason.Error"/> stop, so a consumer can classify the failure (a refusal is not a
    /// server fault). Never serialized.</summary>
    [JsonIgnore]
    public Exception? Fault { get; init; }
}
