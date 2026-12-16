using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The requests the three real consumers build for a family whose settings the user left alone.</summary>
internal static class MusicConsumerRequests
{
    /// <summary>What SwarmUI's AudioLab sends for every model.</summary>
    internal static MusicRequest AudioLab() => new()
    {
        Prompt = "a song",
        Duration = 10,
        CfgIntervalStart = 0,
        CfgIntervalEnd = 1,
        Thinking = true,
        LmTemperature = 0.85,
        LmCfgScale = 2.0,
        LmTopK = 0,
        LmTopP = 0.9,
        RepaintStart = 0,
        RepaintEnd = 0,
        CoverStrength = 0.5,
        MaskAwayClip = false,
        Genre = null,
        LmNegativePrompt = "",
        VocalLanguage = "",
    };

    /// <summary>What the SwarmUI backend sends on top of the AudioLab values.</summary>
    internal static MusicRequest SwarmBackend() => AudioLab() with { KeyScale = "", TimeSignature = "", VocalLanguage = "", Genre = "" };

    /// <summary>What the CLI sends when no flag was given.</summary>
    internal static MusicRequest Cli() => new() { Prompt = "a song", Genre = "", Yue2Cot = "", Yue2Abc = "" };
}
