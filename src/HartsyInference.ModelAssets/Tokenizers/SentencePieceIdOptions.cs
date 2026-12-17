namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Where SentencePiece implementations disagree on the ids of the same text, which one to follow. The
/// caller that knows the model picks it: a model whose upstream loads the <c>.model</c> file with sentencepiece wants
/// <see cref="ModelFile"/>; one whose upstream loads a Hugging Face <c>tokenizer.json</c> converted without byte
/// fallback wants <see cref="HuggingFaceFast"/>.</summary>
public sealed record SentencePieceIdOptions
{
    /// <summary>sentencepiece's own <c>EncodeAsIds</c> on the model file, byte fallback included.</summary>
    public static SentencePieceIdOptions ModelFile { get; } = new();

    /// <summary>Hugging Face's fast tokenizer for a unigram model converted without byte fallback (its
    /// <c>Replace(" {2,}", " ")</c> normalizer and <c>Metaspace</c> pre-tokenizer): every option on.</summary>
    public static SentencePieceIdOptions HuggingFaceFast { get; } = new()
    {
        CollapseSpaceRuns = true,
        LeadingSpaceIsTheWordMarker = true,
        OneUnknownPerRun = true,
    };

    /// <summary>Runs of two or more ASCII spaces become one before encoding.</summary>
    public bool CollapseSpaceRuns { get; init; }

    /// <summary>A text that starts with a space gets no second word marker: the leading space is the marker the model
    /// would otherwise prepend (sentencepiece's dummy prefix is added unconditionally).</summary>
    public bool LeadingSpaceIsTheWordMarker { get; init; }

    /// <summary>Each run of characters no piece covers becomes one unknown id, instead of byte-fallback pieces or one
    /// unknown id per character.</summary>
    public bool OneUnknownPerRun { get; init; }
}
