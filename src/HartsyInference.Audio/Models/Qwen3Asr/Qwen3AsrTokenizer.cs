using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>The Qwen3-ASR tokenizer: Qwen's byte-level BPE plus the checkpoint's added tokens (<c>added_tokens_decoder</c> of
/// <c>tokenizer_config.json</c>), and the two prompts upstream builds: the recogniser's chat turn and the aligner's word list.</summary>
/// <remarks>Every added token, special or not, is matched as a literal before BPE, as the Hugging Face tokenizer does. Decoding
/// drops special tokens and keeps the others' literals, which is how <c>&lt;asr_text&gt;</c> survives to the parser.</remarks>
public sealed class Qwen3AsrTokenizer : IDisposable
{
    /// <summary>The recogniser's end tokens (<c>&lt;|im_end|&gt;</c>, <c>&lt;|endoftext|&gt;</c>), upstream's <c>generate</c> default.</summary>
    public static readonly int[] StopIds = [151_645, 151_643];

    private const string AudioStart = "<|audio_start|>";
    private const string AudioPad = "<|audio_pad|>";
    private const string AudioEnd = "<|audio_end|>";
    private const string Timestamp = "<timestamp>";

    private readonly Qwen2Tokenizer _bpe;
    private readonly Dictionary<string, int> _literals;
    private readonly Dictionary<int, (byte[] Bytes, bool Special)> _added;
    private int _disposed;

    /// <summary>Wraps <paramref name="bpe"/>, which this tokenizer then owns, with the added tokens <paramref name="added"/>.</summary>
    public Qwen3AsrTokenizer(Qwen2Tokenizer bpe, IReadOnlyDictionary<int, (string Content, bool Special)> added)
    {
        ArgumentNullException.ThrowIfNull(bpe);
        ArgumentNullException.ThrowIfNull(added);
        _bpe = bpe;
        _literals = new Dictionary<string, int>(StringComparer.Ordinal);
        _added = [];
        foreach ((int id, (string content, bool special)) in added)
        {
            _literals[content] = id;
            _added[id] = (Encoding.UTF8.GetBytes(content), special);
        }
        foreach (string required in (string[])[AudioStart, AudioPad, AudioEnd, "<|im_start|>", "<|im_end|>"])
        {
            if (!_literals.ContainsKey(required)) throw new InvalidDataException($"The tokenizer has no {required} token.");
        }
    }

    /// <summary>Loads <c>vocab.json</c>, <c>merges.txt</c> and <c>tokenizer_config.json</c> from a checkpoint folder.</summary>
    public static Qwen3AsrTokenizer FromDirectory(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        IReadOnlyDictionary<int, (string, bool)> added = ReadAddedTokens(File.ReadAllText(Path.Combine(directory, "tokenizer_config.json")));
        Qwen2Tokenizer bpe = new(Path.Combine(directory, "vocab.json"), Path.Combine(directory, "merges.txt"));
        try
        {
            return new Qwen3AsrTokenizer(bpe, added);
        }
        catch
        {
            bpe.Dispose();
            throw;
        }
    }

    /// <summary>The <c>added_tokens_decoder</c> table of a <c>tokenizer_config.json</c>.</summary>
    public static IReadOnlyDictionary<int, (string Content, bool Special)> ReadAddedTokens(string tokenizerConfigJson)
    {
        using JsonDocument document = JsonDocument.Parse(tokenizerConfigJson);
        if (!document.RootElement.TryGetProperty("added_tokens_decoder", out JsonElement table) || table.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("tokenizer_config.json has no added_tokens_decoder table.");
        Dictionary<int, (string, bool)> added = [];
        foreach (JsonProperty entry in table.EnumerateObject())
        {
            string content = entry.Value.GetProperty("content").GetString() ?? throw new InvalidDataException($"Added token {entry.Name} has no content.");
            bool special = entry.Value.TryGetProperty("special", out JsonElement s) && s.ValueKind == JsonValueKind.True;
            added[int.Parse(entry.Name, System.Globalization.CultureInfo.InvariantCulture)] = (content, special);
        }
        return added;
    }

    /// <summary>The ids of <paramref name="text"/>, added-token literals first.</summary>
    public int[] Encode(string text)
    {
        ThrowIfDisposed();
        return _bpe.EncodeExact(text, _literals);
    }

    /// <summary>The text of <paramref name="ids"/> with special tokens dropped (upstream <c>skip_special_tokens=True</c>);
    /// malformed UTF-8 becomes U+FFFD.</summary>
    public string Decode(IReadOnlyList<int> ids)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(ids);
        List<byte> bytes = new(ids.Count * 3);
        foreach (int id in ids)
        {
            if (_added.TryGetValue(id, out (byte[] Bytes, bool Special) token))
            {
                if (!token.Special) bytes.AddRange(token.Bytes);
            }
            else if (_bpe.TokenBytes(id, includeSpecial: false) is { } piece)
            {
                bytes.AddRange(piece);
            }
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }

    /// <summary>Upstream's recogniser prompt: the chat template with <paramref name="context"/> as the system turn, the audio as
    /// <paramref name="audioTokens"/> placeholders, the assistant turn opened, and with <paramref name="forcedLanguage"/>
    /// <c>language X&lt;asr_text&gt;</c> appended so the model writes the transcript only.</summary>
    public int[] RecognizerPrompt(int audioTokens, string? context = null, string? forcedLanguage = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(audioTokens, 1);
        StringBuilder sb = new();
        sb.Append("<|im_start|>system\n").Append(context ?? string.Empty).Append("<|im_end|>\n");
        sb.Append("<|im_start|>user\n").Append(AudioStart).Insert(sb.Length, AudioPad, audioTokens).Append(AudioEnd).Append("<|im_end|>\n");
        sb.Append("<|im_start|>assistant\n");
        if (!string.IsNullOrEmpty(forcedLanguage)) sb.Append("language ").Append(forcedLanguage).Append(Qwen3AsrText.AsrTextTag);
        return Encode(sb.ToString());
    }

    /// <summary>Upstream's aligner input: the audio placeholders, then each word followed by two <c>&lt;timestamp&gt;</c> tokens,
    /// with no chat template.</summary>
    public int[] AlignerPrompt(int audioTokens, IReadOnlyList<string> words)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(audioTokens, 1);
        ArgumentNullException.ThrowIfNull(words);
        StringBuilder sb = new();
        sb.Append(AudioStart).Insert(sb.Length, AudioPad, audioTokens).Append(AudioEnd);
        foreach (string word in words) sb.Append(word).Append(Timestamp).Append(Timestamp);
        return Encode(sb.ToString());
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <summary>Releases the BPE tokenizer.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) _bpe.Dispose();
    }
}
