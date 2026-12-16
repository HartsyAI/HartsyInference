namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Abstraction over a decoder-LLM tokenizer so the generation pipeline and chat templates work with any model (not just Qwen). Implemented by <see cref="GgufTokenizer"/> (built from GGUF metadata) and by the per-family tokenizers. Encoding is special-token aware so a rendered chat template's control-token literals (e.g. <c>&lt;|im_start|&gt;</c>, <c>&lt;|begin_of_text|&gt;</c>, <c>[INST]</c>) map to their real ids.</summary>
public interface ILlmTokenizer
{
    /// <summary>Encodes text to ids. When <paramref name="addSpecial"/> is true, registered special/control tokens appearing literally in <paramref name="text"/> are emitted as their ids (the rest is BPE); when false, the whole string is ordinary BPE. Chat templates render to a string then encode with <paramref name="addSpecial"/> = true.</summary>
    int[] Encode(string text, bool addSpecial);

    /// <summary>Ordinary BPE encode with no special-token handling (plain content text).</summary>
    int[] EncodeOrdinary(string text);

    /// <summary>Ordinary encode of text that directly follows a special token; the same as <see cref="EncodeOrdinary"/> unless the tokenizer prefixes only the start of a text (SentencePiece <c>prepend_scheme = first</c>).</summary>
    int[] EncodeAfterSpecial(string text) => EncodeOrdinary(text);

    /// <summary>Decodes ids back to UTF-8 text (byte-level reversed), skipping special/control tokens.</summary>
    string Decode(IReadOnlyList<int> ids);

    /// <summary>UTF-8 bytes token <paramref name="id"/> contributes to decoded text (empty for an id <see cref="Decode"/> skips, literal bytes for a special token when <paramref name="includeSpecial"/>); null when this tokenizer cannot report bytes and callers must re-decode.</summary>
    byte[]? TokenBytes(int id, bool includeSpecial) => null;

    /// <summary>Id of a special/control token by its literal string, or null if not a known special token.</summary>
    int? SpecialId(string token);

    /// <summary>Id of an added token by its literal whether or not the vocabulary calls it special, or null. A model whose <c>tokenizer.json</c> lists <c>&lt;think&gt;</c> as an ordinary added
    /// token (Nanbeige) has no <see cref="SpecialId"/> for it; reasoning markers are looked up here. The default is <see cref="SpecialId"/>.</summary>
    int? AddedTokenId(string literal) => SpecialId(literal);

    /// <summary>Every special/control literal this tokenizer maps to an id, longest first. Empty when the tokenizer cannot report them, in which case content is not escaped.</summary>
    IReadOnlyList<string> SpecialLiterals => Array.Empty<string>();

    /// <summary>Beginning-of-sequence id, or null if the model has none.</summary>
    int? BosId { get; }

    /// <summary>Primary end-of-sequence id, or null.</summary>
    int? EosId { get; }

    /// <summary>All ids that should stop generation (EOS plus end-of-turn / end-of-message variants).</summary>
    IReadOnlyList<int> StopIds { get; }

    /// <summary>BOS token literal (for chat templates that reference <c>bos_token</c>), or null.</summary>
    string? BosToken { get; }

    /// <summary>EOS token literal (for chat templates that reference <c>eos_token</c>), or null.</summary>
    string? EosToken { get; }
}
