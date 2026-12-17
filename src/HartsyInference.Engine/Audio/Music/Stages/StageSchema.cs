namespace HartsyInference.Engine.Audio;

/// <summary>What a family saves after each stage and how a resume treats the request, as data: the container reads, writes and checks every bundle against it, and a family adds no code to the format.</summary>
internal sealed class StageSchema
{
    /// <summary>The family id; a bundle made by another family is refused.</summary>
    public required string Family { get; init; }

    /// <summary>The stage outputs in run order. A bundle holds a leading run of them.</summary>
    public required IReadOnlyList<StageOutput> Outputs { get; init; }

    /// <summary>How each request field is read when a bundle is resumed.</summary>
    public required IReadOnlyList<StageFieldRule> Fields { get; init; }

    /// <summary>The largest bundle the reader accepts, checked before anything is allocated.</summary>
    public required long MaxBytes { get; init; }

    /// <summary>The family's own checks of what the arrays hold (token ranges, shapes against one another, finite values); null when they are fine, else what is wrong.</summary>
    public required Func<StageOutputs, string?> CheckContent { get; init; }

    /// <summary>The stages a resume can start at, in run order.</summary>
    public IReadOnlyList<string> ResumeStages => [.. Outputs.Select(output => output.ResumeStage)];
}
