namespace HartsyInference.Engine.Audio;

/// <summary>The stage names the music families report, shared so a host sees the same word for the same kind of work.</summary>
internal static class MusicStageNames
{
    /// <summary>Loading the model; reported before a run only when the model is not already resident.</summary>
    public const string Loading = "loading";

    /// <summary>Writing a score from a recording (a cover that goes through a score), before the music model loads.</summary>
    public const string Transcribe = "transcribe";

    /// <summary>A symbolic plan (YuE2's ABC score, ACE-Step's 5 Hz planner).</summary>
    public const string Score = "score";

    /// <summary>An autoregressive pass over codec frames or tokens.</summary>
    public const string Tokens = "tokens";

    /// <summary>YuE2's semantic token pass.</summary>
    public const string Semantic = "semantic";

    /// <summary>YuE2's acoustic flow.</summary>
    public const string Acoustic = "acoustic";

    /// <summary>A diffusion or flow sampling loop.</summary>
    public const string Denoise = "denoise";

    /// <summary>The flow-matching pass of a model that also has an autoregressive one.</summary>
    public const string Flow = "flow";

    /// <summary>Turning latents or codes into a waveform.</summary>
    public const string Decode = "decode";

    /// <summary>The optional cleanup of the finished waveform.</summary>
    public const string Cleanup = "cleanup";
}
