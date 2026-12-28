namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Whether a generation's host memory fits this machine, and why.</summary>
public sealed record HostMemoryFit
{
    /// <summary>The verdict.</summary>
    public required HostMemoryVerdict Verdict { get; init; }

    /// <summary>The estimate the verdict was judged from.</summary>
    public required HostMemoryEstimate Estimate { get; init; }

    /// <summary>The machine's host RAM, as <c>HostMemoryInfo.TotalBytes</c> read it; null when unknown.</summary>
    public long? TotalBytes { get; init; }

    /// <summary>Incremental load budget, when this forecast separates checkpoint load from generation.</summary>
    public HostLoadBudget? Load { get; init; }

    /// <summary>Known generation allocations for a mesh request, separate from checkpoint loading.</summary>
    public MeshWorkspaceBudget? Mesh { get; init; }

    /// <summary>Known extra CPU buffers for mesh part segmentation, separate from model loading.</summary>
    public SegmentationWorkspaceBudget? Segmentation { get; init; }

    /// <summary>Known CPU allocations during a standalone vision request.</summary>
    public VisionWorkspaceBudget? Vision { get; init; }

    /// <summary>CPU memory for a standalone image embedding, including mapped weights and conversion.</summary>
    public ImageEmbeddingBudget? ImageEmbedding { get; init; }

    /// <summary>Known CPU allocations during music generation, including the effective decoder batch.</summary>
    public MusicWorkspaceBudget? Music { get; init; }

    /// <summary>Disjoint encoder and VAE stages of a mesh image conditioner.</summary>
    public ConditioningWorkspaceBudget? Conditioning { get; init; }

    /// <summary>A one-line, user-facing explanation that names the requirement.</summary>
    public required string Reason { get; init; }
}
