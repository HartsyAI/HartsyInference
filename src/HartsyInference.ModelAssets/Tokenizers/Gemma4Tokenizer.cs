namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Gemma 4's tokenizer for LTX-2.5, built from the HuggingFace <c>tokenizer.json</c> that the checkpoint ships <i>inside</i> its text-encoder safetensors as the U8 <c>tokenizer_json</c> tensor.
/// It is the shared <see cref="SentencePieceBpeTokenizer"/> read with the raw-text added-token search this class has always used (so LTX-2.5 conditioning ids stay as they were),
/// plus the conditioning-sequence helpers LTX-2.5 needs.</summary>
public sealed class Gemma4Tokenizer : ILtx2PromptTokenizer
{
    /// <summary>Padding token id (<c>&lt;pad&gt;</c>).</summary>
    public const int PadTokenId = 0;

    /// <summary>End-of-sequence token id (<c>&lt;eos&gt;</c>). Never appended for conditioning.</summary>
    public const int EosTokenId = 1;

    /// <summary>Beginning-of-sequence token id (<c>&lt;bos&gt;</c>).</summary>
    public const int BosTokenId = 2;

    /// <summary>Sequence length LTX-2.5 pads Gemma 4 conditioning up to.</summary>
    public const int LtxMinLength = 1024;

    private static readonly SentencePieceBpeOptions LegacyOptions = new() { Matching = AddedTokenMatching.RawText, RefusePreTokenizers = false };

    private readonly SentencePieceBpeTokenizer _core;

    private Gemma4Tokenizer(SentencePieceBpeTokenizer core) => _core = core;

    /// <summary>Vocabulary size (highest id + 1).</summary>
    public int VocabSize => _core.VocabSize;

    /// <summary>Parses a Gemma 4 <c>tokenizer.json</c>. Throws when the declared pipeline is not the one this implementation reproduces, rather than silently producing a different tokenization.</summary>
    public static Gemma4Tokenizer FromTokenizerJson(Stream json) => new(SentencePieceBpeTokenizer.FromTokenizerJson(json, LegacyOptions));

    /// <summary>Parses a Gemma 4 <c>tokenizer.json</c> held in memory — the form the LTX-2.5 checkpoint's <c>tokenizer_json</c> tensor takes.</summary>
    public static Gemma4Tokenizer FromTokenizerJson(ReadOnlySpan<byte> json) => new(SentencePieceBpeTokenizer.FromTokenizerJson(json, LegacyOptions));

    /// <summary>Encodes text to ids with <b>no</b> special tokens added — literal special-token strings already in the text still resolve to their ids, which is what the reference tokenizer does.</summary>
    public int[] Encode(string text) => _core.Encode(text);

    /// <summary>RAW ids — BOS + content, NO padding. The pipeline pads to <see cref="LtxMinLength"/> and marks which positions are real; padding here instead would hand the connector 1000+ pad tokens as content.</summary>
    int[] ILtx2PromptTokenizer.EncodeForConditioning(string text) => BuildConditioningSequence(Encode(text), minLength: 0);

    /// <summary>ComfyUI conditions Gemma 4 at 1024 tokens, and length is part of the conditioning.</summary>
    int ILtx2PromptTokenizer.MinimumConditioningLength => LtxMinLength;

    /// <inheritdoc/>
    /// <remarks><see cref="Encode"/> adds no special tokens, so a span needs no BOS stripped — unlike the
    /// SentencePiece-backed Gemma 3 tokenizer, whose every call prepends one.</remarks>
    IReadOnlyList<int> ILtx2PromptTokenizer.EncodeSpan(string text) => Encode(text);

    /// <inheritdoc/>
    int ILtx2PromptTokenizer.ConditioningStartId => BosTokenId;

    /// <summary>Prepends BOS unless <paramref name="ids"/> already starts with it (upstream both dropped and duplicated it at different times), never appends EOS, and right-pads to <paramref name="minLength"/>. Sequences already longer than <paramref name="minLength"/> are returned unpadded — the reference caps length at <c>min_length</c>, not a maximum.</summary>
    public static int[] BuildConditioningSequence(ReadOnlySpan<int> ids, int minLength = LtxMinLength,
        int bosId = BosTokenId, int padId = PadTokenId)
    {
        if (minLength < 0) throw new ArgumentOutOfRangeException(nameof(minLength), "Minimum length cannot be negative.");
        bool hasBos = ids.Length > 0 && ids[0] == bosId;
        int contentLength = hasBos ? ids.Length : ids.Length + 1;
        int[] output = new int[Math.Max(contentLength, minLength)];
        // Right-padded, matching the rest of the engine. Upstream LEFT-pads and masks, which puts a real token at
        // RoPE position `len-n .. len-1` rather than `0 .. n-1`; that divergence is real on any prompt shorter than
        // the conditioning length and is recorded in docs/Research/LTX_2_5.md, but switching sides was measured NOT
        // to change prompt adherence, so the engine's existing side stands.
        int cursor = 0;
        if (!hasBos) output[cursor++] = bosId;
        for (int i = 0; i < ids.Length; i++) output[cursor++] = ids[i];
        for (int i = cursor; i < output.Length; i++) output[i] = padId;
        return output;
    }

    /// <summary>Decodes ids back to text, skipping special tokens and reassembling <c>&lt;0xNN&gt;</c> fallbacks.</summary>
    public string Decode(IReadOnlyList<int> ids) => _core.Decode(ids);
}
