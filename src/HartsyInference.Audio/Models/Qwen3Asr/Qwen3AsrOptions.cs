namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>Settings for <see cref="Qwen3AsrRecognizer.Transcribe"/>; the defaults are Duo's <c>duo/preprocessing/speech.py</c>.</summary>
public sealed record Qwen3AsrOptions
{
    /// <summary>A language to force (for example <c>English</c>), which makes the model write the transcript only; null lets
    /// it detect the language, as Duo does.</summary>
    public string? Language { get; init; }

    /// <summary>System-turn text given to the recogniser (upstream <c>context</c>).</summary>
    public string Context { get; init; } = string.Empty;

    /// <summary>Most tokens the recogniser writes per chunk (Duo passes 1,024). It also sizes the KV cache.</summary>
    public int MaxNewTokens { get; init; } = 1_024;

    /// <summary>Longest chunk the audio is cut into before recognition; null is upstream's 180 s with word times, 1,200 s without.</summary>
    public double? MaxChunkSeconds { get; init; }

    /// <summary>Whether to run the forced aligner for word times.</summary>
    public bool WordTimes { get; init; } = true;

    /// <summary>The audio towers' attention span; <see cref="Qwen3AsrAttentionSpan.Full"/> is the transformers default Duo loads.</summary>
    public Qwen3AsrAttentionSpan AttentionSpan { get; init; } = Qwen3AsrAttentionSpan.Full;
}
