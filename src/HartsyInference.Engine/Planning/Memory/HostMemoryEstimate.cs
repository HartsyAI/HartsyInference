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

    /// <summary>Known per-clip host buffers, when the recipe can resolve the requested geometry.</summary>
    public HostVideoBudget? Video { get; init; }

    /// <summary>Coexisting owned weight copies required even on a resident route.</summary>
    internal long StagedBytes { get; init; }

    /// <summary>All mapped inputs close before generation, as with SDXL's owned tensors.</summary>
    internal bool ClosesMappingsAfterLoad { get; init; }

    /// <summary>Temporary conversion storage included in the load peak but released before warm reuse.</summary>
    internal long ConversionScratchBytes { get; init; }

    /// <summary>Largest coexisting owned and mapped allocation for a loader that opens its files in stages.</summary>
    internal long? LoadPeakWithMappings { get; init; }

    /// <summary>Additional persistent allocations made on the first prompt and included in the peak.</summary>
    internal long FirstPromptBytes { get; init; }

    /// <summary>CPU generation workspace after closing the file that supplied the owned tensors.</summary>
    internal long CpuWorkspaceBytes { get; init; }

    /// <summary>The owned bytes that can refuse a run: the copies a measured recipe declaration says the load makes. The runtime, the
    /// streaming staging and undeclared or unmeasured copies only warn.</summary>
    public long FirmBytes => Parts.Where(part => part.Firm).Sum(part => part.OwnedBytes);

    /// <summary>The mapping charge beyond already counted workspace. Borrowed weights remain
    /// live even if the loader also widened some tensors into owned storage.</summary>
    internal long AdditionalMappedBytes(bool cached) => ClosesMappingsAfterLoad
        ? cached ? 0 : Math.Max(0, MappedBytes - CpuWorkspaceBytes)
        : !cached && LoadPeakWithMappings is long combined ? combined - OwnedBytes : MappedBytes;

    /// <summary>Peak across load and generation, including the file pages.</summary>
    public long TotalBytes => checked(OwnedBytes + AdditionalMappedBytes(cached: false));
}
