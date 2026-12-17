namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>How a <see cref="MagentaRtSession"/> starts: its sampling, seed, first conditioning and forced silence. Sampling,
/// style, role and guidance can change later, between frames.</summary>
public sealed record MagentaRtSessionOptions
{
    /// <summary>Sampling temperature; zero is greedy. Upstream's default is 1.0.</summary>
    public float Temperature { get; init; } = 1f;

    /// <summary>Codes kept before each draw. Upstream's default is 30.</summary>
    public int TopK { get; init; } = 30;

    /// <summary>Seed of the session's draws.</summary>
    public int Seed { get; init; }

    /// <summary>The first style tokens (MusicCoCa, one per level), or null to start with the style masked.</summary>
    public IReadOnlyList<int>? Style { get; init; }

    /// <summary>Leading style levels kept; the finer ones are masked.</summary>
    public int StyleLevels { get; init; } = MagentaRtConditioning.DefaultStyleLevels;

    /// <summary>The first role id (see <see cref="MagentaRtConditioning.RoleNames"/>), or null to mask it.</summary>
    public int? Role { get; init; }

    /// <summary>The first guidance scales.</summary>
    public MagentaRtGuidance Guidance { get; init; } = MagentaRtGuidance.Default;

    /// <summary>Generated frames forced to the silent codes from the start of the stream (upstream's
    /// <c>forced_silence_sec</c> · 25).</summary>
    public int ForcedSilenceFrames { get; init; }

    /// <summary>The code of each codebook for silent audio, used for forced silence and silent prefill; null takes
    /// <see cref="MagentaDepthformerConfig.SilentCodes"/>.</summary>
    public IReadOnlyList<int>? SilentCodes { get; init; }
}
