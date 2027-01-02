using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>Experimental 25 fps MAGI-2 text-to-video request with explicit local checkpoints.
/// Set expert RAM and VRAM caps through Memory. Uncached experts are streamed from W4A8.</summary>
public sealed record Magi2Request(string Transformer, string TextGguf, string WanVae, string EarVae, string AudioStats,
    string Prompt, int Width, int Height, double Seconds, long Seed, int Steps = 16, MemoryPolicy? Memory = null)
{
    /// <summary>Part of ExpertCacheRam for packed reads, in 16 MiB windows. Zero preserves the decoded cache policy.</summary>
    public int PackedReadAheadBytes { get; init; }

    /// <summary>Dedicated local directory for saving and resuming completed steps. Null disables persistence.</summary>
    public string? CheckpointDirectory { get; init; }

    /// <summary>Decode the latest saved latents without advancing the sampler.</summary>
    public bool PreviewCheckpoint { get; init; }
}
