namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>A Gemma-family BPE tokenizer read from a HuggingFace <c>tokenizer.json</c>: the shared <see cref="SentencePieceBpeTokenizer"/> with the raw-text added-token search
/// Breeze's callers rely on (added tokens such as <c>&lt;bos&gt;</c>, <c>&lt;|AUDIO|&gt;</c>, <c>[S0]</c> are matched literally anywhere in the text, longest first).</summary>
public sealed class SentencePieceBpeJson
{
    private static readonly SentencePieceBpeOptions LegacyOptions = new() { Matching = AddedTokenMatching.RawText, RefusePreTokenizers = false };

    private readonly SentencePieceBpeTokenizer _core;

    /// <summary>Token id of <c>&lt;bos&gt;</c> (2 in Gemma), or -1.</summary>
    public int BosId { get; }

    public SentencePieceBpeJson(Stream json)
    {
        _core = SentencePieceBpeTokenizer.FromTokenizerJson(json, LegacyOptions);
        BosId = _core.AddedTokenId("<bos>") ?? -1;
    }

    /// <summary>Tokenizes <paramref name="text"/>, parsing added tokens inline. No BOS is added; callers put
    /// <c>&lt;bos&gt;</c> in the text when they want it (HF's template adds it only for <c>add_special_tokens=True</c>).</summary>
    public int[] Encode(string text) => _core.Encode(text);
}
