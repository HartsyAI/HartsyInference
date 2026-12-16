using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Cohere Transcribe's text side: the decoder prompt (read from the tokenizer's special tokens, not hardcoded) and the decoding of generated ids.
/// The model reads no text, so its tokenizer is only ever asked to decode and to name its control tokens; the byte-fallback BPE and its decoder
/// (metaspace to space, byte runs fused, one leading space stripped) are the shared <see cref="SentencePieceBpeTokenizer"/>. The file's
/// <c>Precompiled</c> normalizer only matters when encoding text, which the engine does for no Cohere input, so it is not loaded.</summary>
public sealed class CohereAsrTokenizer
{
    /// <summary>The languages the prompt can name, as the upstream processor lists them.</summary>
    public static IReadOnlyList<string> Languages { get; } =
        ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

    private readonly SentencePieceBpeTokenizer _tokenizer;
    private readonly int _startToken;

    private CohereAsrTokenizer(SentencePieceBpeTokenizer tokenizer, int startToken)
    {
        _tokenizer = tokenizer;
        _startToken = startToken;
    }

    /// <summary>Loads <c>tokenizer.json</c> from <paramref name="path"/>; <paramref name="decoderStartTokenId"/> is the config's first prompt token.</summary>
    public static CohereAsrTokenizer FromFile(string path, int decoderStartTokenId)
    {
        SentencePieceBpeTokenizer tokenizer = SentencePieceBpeTokenizer.FromFile(path, new SentencePieceBpeOptions { Strict = false });
        return new CohereAsrTokenizer(tokenizer, decoderStartTokenId);
    }

    /// <summary>The decoder prompt <c>[start, startofcontext, startoftranscript, pnc, mode, language]</c>.</summary>
    /// <param name="language">A code from <see cref="Languages"/>, or null to let the model name the language (the <c>unklang</c> token).</param>
    /// <param name="verbatim">The verbatim transcription style; otherwise the clean one.</param>
    /// <exception cref="NotSupportedException">The language is not one the model was trained on.</exception>
    public int[] Prompt(string? language, bool verbatim)
    {
        string languageToken = language is null ? "<|unklang|>" : $"<|{Normalize(language)}|>";
        return
        [
            _startToken,
            Special("<|startofcontext|>"),
            Special("<|startoftranscript|>"),
            Special("<|pnc|>"),
            Special(verbatim ? "<|verbatim|>" : "<|clean|>"),
            Special(languageToken),
        ];
    }

    /// <summary>The text of generated <paramref name="ids"/>: control tokens dropped, trimmed.</summary>
    public string Decode(IReadOnlyList<int> ids) => _tokenizer.Decode(ids, skipSpecial: true).Trim();

    /// <summary>The id of a control token such as <c>&lt;|en|&gt;</c>.</summary>
    public int Special(string token) =>
        _tokenizer.SpecialId(token) ?? throw new InvalidDataException($"The Cohere Transcribe tokenizer has no control token '{token}'.");

    private static string Normalize(string language)
    {
        string code = language.Trim().ToLowerInvariant();
        int dash = code.IndexOfAny(['-', '_']);
        if (dash > 0)
        {
            code = code[..dash];
        }
        if (!Languages.Contains(code))
        {
            throw new NotSupportedException(
                $"Cohere Transcribe does not cover language '{language}'. It speaks: {string.Join(", ", Languages)} (or leave the language unset to detect it).");
        }
        return code;
    }
}
