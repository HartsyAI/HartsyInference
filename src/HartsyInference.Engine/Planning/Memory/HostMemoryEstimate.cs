namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The host memory a generation holds for its whole run, before any weight is loaded.</summary>
/// <remarks>Split by what backs it. <see cref="OwnedBytes"/> is anonymous memory: the process commits it, and with too little RAM
/// it pages to the page file. <see cref="MappedBytes"/> are views of the checkpoint files: they cost page cache, and with too
/// little RAM they are re-read from disk, which a streamed run does for every block of every step.</remarks>
public sealed record HostMemoryEstimate
{
    /// <summary>Owned copies: narrowed or unpacked weights, F32 embedding tables, the runtime and the streaming staging.</summary>
    public required long OwnedBytes { get; init; }

    /// <summary>Weights read as views of their files.</summary>
    public required long MappedBytes { get; init; }

    /// <summary>Whether the family's recipe declared its host copies; when not, the denoiser is counted as mapped (a lower bound).</summary>
    public required bool Declared { get; init; }

    /// <summary>Owned and mapped bytes per part, for the message a refusal or warning gives.</summary>
    public required IReadOnlyList<HostMemoryPart> Parts { get; init; }

    /// <summary>Everything the run keeps in host memory.</summary>
    public long TotalBytes => OwnedBytes + MappedBytes;
}
