namespace HartsyInference.Engine.Requests;

/// <summary>One chat message: an author role, its text, any attached images (for vision-language models), and the tool-call fields an assistant or tool turn carries.</summary>
public sealed record TextMessage
{
    /// <summary>The author role.</summary>
    public required TextRole Role { get; init; }

    /// <summary>The message text.</summary>
    public required string Content { get; init; }

    /// <summary>Attached images for multimodal turns; null/empty for text-only.</summary>
    public IReadOnlyList<ImageData>? Images { get; init; }

    /// <summary>For interleaved input, the UTF-16 offset in <see cref="Content"/> of each image in order. Inkling 2 places
    /// images before the text when this is null.</summary>
    public IReadOnlyList<int>? ImageTextOffsets { get; init; }

    /// <summary>An attached video container (decoded with ffmpeg and sampled per the model's video settings), for video-capable models.
    /// A model without video input refuses a request that carries one.</summary>
    public VideoClip? Video { get; init; }

    /// <summary>An attached video as already-decoded frames with their times, in time order; used instead of <see cref="Video"/> when
    /// the caller decodes or samples itself. Taken as given: no further sampling.</summary>
    public IReadOnlyList<TimedImage>? VideoFrames { get; init; }

    /// <summary>Tool calls an <see cref="TextRole.Assistant"/> turn made; null for a plain turn.</summary>
    public IReadOnlyList<NativeToolCall>? ToolCalls { get; init; }

    /// <summary>Id of the assistant tool call a <see cref="TextRole.Tool"/> turn answers.</summary>
    public string? ToolCallId { get; init; }

    /// <summary>Name of the tool a <see cref="TextRole.Tool"/> turn answers for (OpenAI's <c>name</c>).</summary>
    public string? Name { get; init; }

    /// <summary>Prior assistant reasoning, for templates that render it in the conversation.</summary>
    public string? ReasoningContent { get; init; }
}
