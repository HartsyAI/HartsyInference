namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>What <see cref="Qwen3AsrRecognizer.Transcribe"/> heard: upstream's <c>ASRTranscription</c>.</summary>
public sealed record Qwen3AsrTranscription
{
    /// <summary>The detected (or forced) language, chunk languages merged; empty for silence.</summary>
    public required string Language { get; init; }

    /// <summary>The transcript, chunk texts concatenated.</summary>
    public required string Text { get; init; }

    /// <summary>The aligned units with their times in seconds from the first sample; empty without word times.</summary>
    public required IReadOnlyList<Qwen3AsrWord> Words { get; init; }

    /// <summary>Tokens the recogniser wrote, over all chunks.</summary>
    public required int GeneratedTokens { get; init; }

    /// <summary>True when a chunk's decoding stopped at the token limit instead of an end token.</summary>
    public required bool HitTokenLimit { get; init; }

    /// <summary>True when a chunk was detected as a language the aligner cannot split into words (Japanese, Korean), so its
    /// text has no word times.</summary>
    public bool AlignmentSkipped { get; init; }
}
