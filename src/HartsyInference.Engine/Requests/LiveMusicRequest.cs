using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>How a live music stream starts. Style and sampling can change later through <see cref="Services.ILiveMusicSession"/>; null takes the
/// model's own default.</summary>
public sealed record LiveMusicRequest
{
    /// <summary>Placement and retention constraints for the pinned runner. Fixed for this session.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>The first style as text, such as "disco funk". Ignored when <see cref="StyleTokens"/> is set; with neither, the stream starts
    /// with the style masked.</summary>
    public string? Prompt { get; init; }

    /// <summary>The first style as the model's own style tokens, one per level; wins over <see cref="Prompt"/>.</summary>
    public IReadOnlyList<int>? StyleTokens { get; init; }

    /// <summary>Seed of the stream's draws.</summary>
    public int Seed { get; init; }

    /// <summary>Sampling temperature; zero is greedy.</summary>
    public float? Temperature { get; init; }

    /// <summary>Codes kept before each draw.</summary>
    public int? TopK { get; init; }

    /// <summary>How strongly the style steers the music (classifier-free guidance on the style).</summary>
    public float? StyleGuidance { get; init; }
}
