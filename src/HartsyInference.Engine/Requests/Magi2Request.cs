using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>Experimental 25 fps MAGI-2 text-to-video request with explicit local checkpoints.
/// Set expert RAM and VRAM caps through Memory. Uncached experts are streamed from W4A8.</summary>
public sealed record Magi2Request(string Transformer, string TextGguf, string WanVae, string EarVae, string AudioStats,
    string Prompt, int Width, int Height, double Seconds, long Seed, int Steps = 16, MemoryPolicy? Memory = null);
