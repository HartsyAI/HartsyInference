using System.Text;
using System.Text.Json;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>How a tokenizer finds its <c>added_tokens</c> in text.</summary>
public enum AddedTokenMatching
{
    /// <summary>Every added token is a literal searched for in the raw text, longest first (what <see cref="Gemma4Tokenizer"/> and <see cref="SentencePieceBpeJson"/> have always done).</summary>
    RawText,

    /// <summary>HuggingFace <c>tokenizers</c>: tokens with <c>normalized: false</c> are matched in the raw text; what is left is normalized, and tokens with
    /// <c>normalized: true</c> are matched in that normalized text, so a run of spaces finds the <c>▁</c>-run token that stands for it. Each search is leftmost-longest.</summary>
    HuggingFace,
}

/// <summary>Settings an <see cref="SentencePieceBpeTokenizer"/> cannot read from <c>tokenizer.json</c> (the model's own <c>generation_config</c> and <c>tokenizer_config</c> decide them).</summary>
public sealed record SentencePieceBpeOptions
{
    /// <summary>How added tokens are found in text; <see cref="AddedTokenMatching.HuggingFace"/> unless a legacy caller keeps the raw-text search.</summary>
    public AddedTokenMatching Matching { get; init; } = AddedTokenMatching.HuggingFace;

    /// <summary>Refuse, by name, a tokenizer.json that declares what this class does not implement (another normalizer, a pre-tokenizer, <c>ignore_merges</c>, dropout, a subword prefix,
    /// an added-token strip flag, <c>byte_fallback</c> off, missing byte pieces). On by default. <see cref="Gemma4Tokenizer"/> and <see cref="SentencePieceBpeJson"/> turn it off
    /// and keep tokenizing such a file as they always did.</summary>
    public bool Strict { get; init; } = true;

    /// <summary>Literal of the beginning-of-sequence token, or null when the model's prompts carry none.</summary>
    public string? BosToken { get; init; }

    /// <summary>Literal of the end-of-sequence token, or null.</summary>
    public string? EosToken { get; init; }

    /// <summary>Literals that stop generation besides <see cref="EosToken"/> (an end-of-turn marker, for instance).</summary>
    public IReadOnlyList<string> StopTokens { get; init; } = [];

    /// <summary>Ids that stop generation besides <see cref="EosToken"/> and <see cref="StopTokens"/>, for a caller that holds ids rather than literals.</summary>
    public IReadOnlyList<int> StopIds { get; init; } = [];
}

/// <summary>The one SentencePiece-style BPE tokenizer read from a HuggingFace <c>tokenizer.json</c>: a <c>Replace(" " → "▁")</c> normalizer, rank-ordered BPE over the
/// whole normalized segment as one word, UTF-8 byte fallback (<c>&lt;0xNN&gt;</c>) and the <c>Replace + ByteFallback + Fuse</c> decoder, with added tokens found as
/// <see cref="AddedTokenMatching"/> says. Gemma, Gemma 4, Breeze and Ergo ship this layout; <see cref="Gemma4Tokenizer"/> and <see cref="SentencePieceBpeJson"/>
/// are thin readers over it. A <c>tokenizer.json</c> that declares anything else (another normalizer, a pre-tokenizer, <c>ignore_merges</c>, dropout, a subword
/// prefix or suffix) is refused by name, never tokenized differently.</summary>
public sealed class SentencePieceBpeTokenizer : ILlmTokenizer
{
    private const char SpaceMeta = '▁';

    private readonly string[] _tokens;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<(string Left, string Right), int> _mergeRanks;
    private readonly int[] _byteToId;
    private readonly int _unkId;
    private readonly AddedToken[] _added;
    private readonly Dictionary<int, AddedToken> _addedById;
    private readonly Dictionary<string, AddedToken> _addedByContent;
    private readonly AddedIndex _rawIndex, _normalizedIndex, _rawOrdinaryIndex, _normalizedOrdinaryIndex;
    private readonly string[] _specialLiterals;
    private readonly IReadOnlyList<int> _stopIds;
    // Metaspace pre-tokenizer (Nanbeige): a leading ▁ is put in front of the text (First: of the first piece only; Always: of every ordinary piece), and the decoder strips the one space it made.
    // With First the prefix goes on the first piece of a whole-prompt Encode only; EncodeOrdinary is a piece of a prompt a template is assembling, so it never starts one.
    private MetaspacePrefix _prefix = MetaspacePrefix.None;

    private enum MetaspacePrefix { None, First, Always }

    private sealed record AddedToken(string Content, int Id, bool Special, bool Normalized);

    /// <summary>Added tokens indexed by first character, each bucket longest first, for a leftmost-longest search.</summary>
    private sealed class AddedIndex
    {
        private readonly Dictionary<char, AddedToken[]> _byFirst;

        public AddedIndex(IEnumerable<AddedToken> tokens)
        {
            _byFirst = tokens.Where(static t => t.Content.Length > 0).GroupBy(static t => t.Content[0])
                .ToDictionary(static g => g.Key, static g => g.OrderByDescending(static t => t.Content.Length).ToArray());
        }

        public bool IsEmpty => _byFirst.Count == 0;

        /// <summary>The longest token that starts at <paramref name="index"/> of <paramref name="text"/>, or null.</summary>
        public AddedToken? MatchAt(string text, int index)
        {
            if (!_byFirst.TryGetValue(text[index], out AddedToken[]? bucket)) return null;
            foreach (AddedToken token in bucket)
                if (index + token.Content.Length <= text.Length && string.CompareOrdinal(text, index, token.Content, 0, token.Content.Length) == 0) return token;
            return null;
        }
    }

    private SentencePieceBpeTokenizer(string[] tokens, Dictionary<string, int> tokenToId, Dictionary<(string, string), int> mergeRanks, int[] byteToId, int unkId,
        AddedToken[] added, SentencePieceBpeOptions options)
    {
        _tokens = tokens;
        _tokenToId = tokenToId;
        _mergeRanks = mergeRanks;
        _byteToId = byteToId;
        _unkId = unkId;
        _added = added;
        Matching = options.Matching;
        _addedById = added.GroupBy(static t => t.Id).ToDictionary(static g => g.Key, static g => g.First());
        _addedByContent = added.GroupBy(static t => t.Content, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.First(), StringComparer.Ordinal);
        // The raw-text search sees every token; the Hugging Face one splits them by their normalized flag.
        _rawIndex = new AddedIndex(options.Matching == AddedTokenMatching.RawText ? added : added.Where(static t => !t.Normalized));
        // tokenizers normalizes a normalized token's text before matching, so a token that contains a space is looked for as its ▁ form.
        _normalizedIndex = new AddedIndex(options.Matching == AddedTokenMatching.RawText ? [] : added.Where(static t => t.Normalized).Select(static t => t with { Content = Normalize(t.Content) }));
        // Ordinary text still meets the added tokens that are not special (whitespace runs, markup), as it does in the reference library; only the special ones are left out.
        _rawOrdinaryIndex = new AddedIndex(options.Matching == AddedTokenMatching.RawText ? [] : added.Where(static t => !t.Normalized && !t.Special));
        _normalizedOrdinaryIndex = new AddedIndex(options.Matching == AddedTokenMatching.RawText ? [] : added.Where(static t => t.Normalized && !t.Special).Select(static t => t with { Content = Normalize(t.Content) }));
        _specialLiterals = [.. added.Where(static t => t.Special).Select(static t => t.Content).Distinct(StringComparer.Ordinal).OrderByDescending(static s => s.Length)];
        BosToken = options.BosToken;
        EosToken = options.EosToken;
        BosId = options.BosToken is not null ? Require(options.BosToken, "bos token") : null;
        EosId = options.EosToken is not null ? Require(options.EosToken, "eos token") : null;
        List<int> stops = [];
        if (EosId is { } eos) stops.Add(eos);
        foreach (string stop in options.StopTokens)
        {
            int id = Require(stop, "stop token");
            if (!stops.Contains(id)) stops.Add(id);
        }
        foreach (int id in options.StopIds)
            if (!stops.Contains(id)) stops.Add(id);
        _stopIds = stops;
    }

    /// <summary>How added tokens are found in text.</summary>
    public AddedTokenMatching Matching { get; }

    /// <summary>Vocabulary size (highest id + 1).</summary>
    public int VocabSize => _tokens.Length;

    /// <inheritdoc/>
    public int? BosId { get; }

    /// <inheritdoc/>
    public int? EosId { get; }

    /// <inheritdoc/>
    public IReadOnlyList<int> StopIds => _stopIds;

    /// <inheritdoc/>
    public string? BosToken { get; }

    /// <inheritdoc/>
    public string? EosToken { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> SpecialLiterals => _specialLiterals;

    /// <summary>Reads a <c>tokenizer.json</c> file.</summary>
    public static SentencePieceBpeTokenizer FromFile(string path, SentencePieceBpeOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using FileStream file = File.OpenRead(path);
        return FromTokenizerJson(file, options);
    }

    /// <summary>Reads a <c>tokenizer.json</c> held in memory.</summary>
    public static SentencePieceBpeTokenizer FromTokenizerJson(ReadOnlySpan<byte> json, SentencePieceBpeOptions? options = null)
    {
        using JsonDocument doc = JsonDocument.Parse(json.ToArray());
        return FromDocument(doc.RootElement, options ?? new SentencePieceBpeOptions());
    }

    /// <summary>Reads a <c>tokenizer.json</c> stream.</summary>
    public static SentencePieceBpeTokenizer FromTokenizerJson(Stream json, SentencePieceBpeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(json);
        using JsonDocument doc = JsonDocument.Parse(json);
        return FromDocument(doc.RootElement, options ?? new SentencePieceBpeOptions());
    }

    private static SentencePieceBpeTokenizer FromDocument(JsonElement root, SentencePieceBpeOptions options)
    {
        if (!root.TryGetProperty("model", out JsonElement model) || model.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException("tokenizer.json has no 'model' object.");
        string? type = model.TryGetProperty("type", out JsonElement t) ? t.GetString() : null;
        if (!string.Equals(type, "BPE", StringComparison.Ordinal))
            throw new NotSupportedException($"SentencePieceBpeTokenizer expects model.type 'BPE'; got '{type}'.");
        MetaspacePrefix metaspace = options.Strict ? ReadMetaspace(root) : MetaspacePrefix.None;
        if (options.Strict)
        {
            if (!(model.TryGetProperty("byte_fallback", out JsonElement bf) && bf.ValueKind == JsonValueKind.True))
                throw new NotSupportedException("SentencePieceBpeTokenizer expects model.byte_fallback = true.");
            if (model.TryGetProperty("ignore_merges", out JsonElement im) && im.ValueKind == JsonValueKind.True)
                throw new NotSupportedException("SentencePieceBpeTokenizer does not implement the ignore_merges shortcut.");
            foreach (string unsupported in new[] { "continuing_subword_prefix", "end_of_word_suffix" })
                if (model.TryGetProperty(unsupported, out JsonElement v) && v.ValueKind == JsonValueKind.String && v.GetString()!.Length > 0)
                    throw new NotSupportedException($"SentencePieceBpeTokenizer does not implement model.{unsupported}.");
            if (model.TryGetProperty("dropout", out JsonElement dropout) && dropout.ValueKind == JsonValueKind.Number && dropout.GetDouble() != 0)
                throw new NotSupportedException("SentencePieceBpeTokenizer does not implement BPE dropout.");
            if (metaspace == MetaspacePrefix.None) ValidateNormalizer(root);
        }
        if (options.Strict && metaspace == MetaspacePrefix.None && root.TryGetProperty("pre_tokenizer", out JsonElement pre) && pre.ValueKind != JsonValueKind.Null && !IsVestigialSplit(pre))
            throw new NotSupportedException("SentencePieceBpeTokenizer expects no pre-tokenizer (or the vestigial Split on a space that follows the Replace normalizer).");

        Dictionary<string, int> tokenToId = new(StringComparer.Ordinal);
        int maxId = -1;
        foreach (JsonProperty kv in model.GetProperty("vocab").EnumerateObject())
        {
            int id = kv.Value.GetInt32();
            tokenToId.TryAdd(kv.Name, id);
            if (id > maxId) maxId = id;
        }

        List<AddedToken> added = [];
        if (root.TryGetProperty("added_tokens", out JsonElement addedTokens) && addedTokens.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement token in addedTokens.EnumerateArray())
            {
                int id = token.GetProperty("id").GetInt32();
                string content = token.GetProperty("content").GetString() ?? throw new InvalidOperationException("added_token has null content.");
                bool special = token.TryGetProperty("special", out JsonElement s) && s.ValueKind == JsonValueKind.True;
                // tokenizers' default: a token is matched on normalized text unless it is special.
                bool normalized = token.TryGetProperty("normalized", out JsonElement n) && n.ValueKind is JsonValueKind.True or JsonValueKind.False ? n.ValueKind == JsonValueKind.True : !special;
                if (options.Strict)
                    foreach (string flag in new[] { "lstrip", "rstrip", "single_word" })
                        if (token.TryGetProperty(flag, out JsonElement f) && f.ValueKind == JsonValueKind.True)
                            throw new NotSupportedException($"SentencePieceBpeTokenizer does not implement the added-token flag '{flag}' (token '{content}').");
                if (content.Length > 0) added.Add(new AddedToken(content, id, special, normalized));
                // An added token's id wins over a vocabulary entry of the same text, as in tokenizers.
                tokenToId[content] = id;
                if (id > maxId) maxId = id;
            }
        }

        string[] tokens = new string[maxId + 1];
        foreach (KeyValuePair<string, int> kv in tokenToId) tokens[kv.Value] = kv.Key;
        for (int i = 0; i < tokens.Length; i++) tokens[i] ??= string.Empty;

        int[] byteToId = new int[256];
        int found = 0;
        for (int b = 0; b < 256; b++)
        {
            if (tokenToId.TryGetValue($"<0x{b:X2}>", out int id)) { byteToId[b] = id; found++; }
            else byteToId[b] = -1;
        }
        if (found != 256 && options.Strict) throw new NotSupportedException($"Byte fallback needs all 256 <0xNN> pieces; found {found}.");

        string? unkToken = model.TryGetProperty("unk_token", out JsonElement unk) && unk.ValueKind == JsonValueKind.String ? unk.GetString() : null;
        int unkId = unkToken is not null && tokenToId.TryGetValue(unkToken, out int u) ? u : -1;
        return new SentencePieceBpeTokenizer(tokens, tokenToId, ReadMerges(model), byteToId, unkId, [.. added], options) { _prefix = metaspace };
    }

    /// <summary>The prefix rule of a <c>Metaspace</c> pre-tokenizer that replaces space with <c>▁</c> and does not split, with no normalizer in front of it (<c>prepend_scheme</c> <c>first</c> or <c>always</c>);
    /// <see cref="MetaspacePrefix.None"/> for any other file, which the Replace-normalizer check then judges.</summary>
    private static MetaspacePrefix ReadMetaspace(JsonElement root)
    {
        if (root.TryGetProperty("normalizer", out JsonElement normalizer) && normalizer.ValueKind == JsonValueKind.Object) return MetaspacePrefix.None;
        if (!root.TryGetProperty("pre_tokenizer", out JsonElement pre) || pre.ValueKind != JsonValueKind.Object
            || !pre.TryGetProperty("type", out JsonElement type) || type.GetString() != "Metaspace") return MetaspacePrefix.None;
        if (!pre.TryGetProperty("replacement", out JsonElement replacement) || replacement.GetString() != "▁")
            throw new NotSupportedException("SentencePieceBpeTokenizer reads a Metaspace pre-tokenizer only with replacement '▁'.");
        if (pre.TryGetProperty("split", out JsonElement split) && split.ValueKind == JsonValueKind.True)
            throw new NotSupportedException("SentencePieceBpeTokenizer does not implement a Metaspace pre-tokenizer that splits.");
        string scheme = pre.TryGetProperty("prepend_scheme", out JsonElement s) && s.ValueKind == JsonValueKind.String ? s.GetString()! : "always";
        return scheme switch
        {
            "first" => MetaspacePrefix.First,
            "always" => MetaspacePrefix.Always,
            _ => throw new NotSupportedException($"SentencePieceBpeTokenizer does not implement Metaspace prepend_scheme '{scheme}'."),
        };
    }

    private int Require(string literal, string what) =>
        _tokenToId.TryGetValue(literal, out int id) ? id : throw new InvalidOperationException($"The {what} '{literal}' is not in the vocabulary.");

    /// <inheritdoc/>
    public int? SpecialId(string token) => _addedByContent.TryGetValue(token, out AddedToken? added) && added.Special ? added.Id : null;

    /// <summary>The id of any added token (special or not) by its literal, or null.</summary>
    public int? AddedTokenId(string literal) => _addedByContent.TryGetValue(literal, out AddedToken? added) ? added.Id : null;

    /// <inheritdoc/>
    public int[] Encode(string text, bool addSpecial)
    {
        ArgumentNullException.ThrowIfNull(text);
        return addSpecial ? Encode(text) : EncodeOrdinary(text);
    }

    /// <summary>Encodes text to ids the way <c>tokenizers</c> does with no special tokens added: added tokens found in the text resolve to their ids, the rest is BPE.</summary>
    public int[] Encode(string text) => EncodeWith(text, _rawIndex, _normalizedIndex, textStartsPrompt: true);

    private int[] EncodeWith(string text, AddedIndex rawIndex, AddedIndex normalizedIndex, bool textStartsPrompt)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length == 0) return [];
        List<int> ids = new(text.Length / 3 + 8);
        bool atStart = textStartsPrompt;
        foreach ((string piece, AddedToken? token) in Split(text, rawIndex))
        {
            if (token is not null) { ids.Add(token.Id); atStart = false; continue; }
            string normalizedPiece = Normalize(piece);
            // tokenizers prepends ▁ only when the piece does not already start with one.
            if ((_prefix == MetaspacePrefix.Always || (_prefix == MetaspacePrefix.First && atStart)) && !normalizedPiece.StartsWith(SpaceMeta)) normalizedPiece = SpaceMeta + normalizedPiece;
            atStart = false;
            if (Matching == AddedTokenMatching.RawText) { ids.AddRange(EncodeBpe(normalizedPiece)); continue; }
            foreach ((string inner, AddedToken? innerToken) in Split(normalizedPiece, normalizedIndex))
            {
                if (innerToken is not null) ids.Add(innerToken.Id);
                else ids.AddRange(EncodeBpe(inner));
            }
        }
        return [.. ids];
    }

    /// <inheritdoc/>
    /// <remarks>Special tokens in the text are ordinary characters here. Added tokens that are not special (a run of spaces or newlines, markup) are still found, because the
    /// reference library finds them in any text it encodes; with <see cref="AddedTokenMatching.RawText"/> there is no added-token search at all.</remarks>
    public int[] EncodeOrdinary(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (Matching == AddedTokenMatching.RawText) return text.Length == 0 ? [] : EncodeBpe(Normalize(text));
        return EncodeWith(text, _rawOrdinaryIndex, _normalizedOrdinaryIndex, textStartsPrompt: false);
    }

    /// <summary>Splits <paramref name="text"/> into the added tokens <paramref name="index"/> finds (leftmost, longest) and the text between them.</summary>
    private static List<(string Piece, AddedToken? Token)> Split(string text, AddedIndex index)
    {
        List<(string, AddedToken?)> parts = [];
        if (index.IsEmpty)
        {
            if (text.Length > 0) parts.Add((text, null));
            return parts;
        }
        int start = 0;
        for (int i = 0; i < text.Length;)
        {
            AddedToken? hit = index.MatchAt(text, i);
            if (hit is null) { i++; continue; }
            if (i > start) parts.Add((text[start..i], null));
            parts.Add((hit.Content, hit));
            i += hit.Content.Length;
            start = i;
        }
        if (start < text.Length) parts.Add((text[start..], null));
        return parts;
    }

    private static string Normalize(string text) => text.Replace(' ', SpaceMeta);

    /// <summary>Rank-ordered BPE over the whole already-normalized segment as one word, byte fallback first so the <c>&lt;0xNN&gt;</c> pieces can merge.</summary>
    private int[] EncodeBpe(string normalized)
    {
        if (normalized.Length == 0) return [];
        List<string> symbols = [];
        for (int i = 0; i < normalized.Length;)
        {
            int len = char.IsHighSurrogate(normalized[i]) && i + 1 < normalized.Length && char.IsLowSurrogate(normalized[i + 1]) ? 2 : 1;
            string piece = normalized.Substring(i, len);
            i += len;
            if (_tokenToId.ContainsKey(piece)) { symbols.Add(piece); continue; }
            // A lone surrogate is U+FFFD in UTF-8; a byte piece the vocabulary lacks stays its literal and resolves to unk below.
            foreach (byte b in Encoding.UTF8.GetBytes(piece)) symbols.Add(_byteToId[b] >= 0 ? _tokens[_byteToId[b]] : $"<0x{b:X2}>");
        }
        MergeSymbols(symbols);
        List<int> ids = new(symbols.Count);
        foreach (string symbol in symbols)
        {
            if (_tokenToId.TryGetValue(symbol, out int id)) { ids.Add(id); continue; }
            if (_unkId >= 0) { ids.Add(_unkId); continue; }
            throw new InvalidOperationException($"BPE merge produced '{symbol}', which is not in the vocab and there is no unk id; the tokenizer.json is corrupt.");
        }
        return [.. ids];
    }

    /// <summary>Applies the merges lowest rank first over a doubly linked view of <paramref name="symbols"/>; equal ranks apply leftmost first.</summary>
    private void MergeSymbols(List<string> symbols)
    {
        int count = symbols.Count;
        if (count < 2) return;
        string[] text = [.. symbols];
        int[] prev = new int[count], next = new int[count];
        bool[] alive = new bool[count];
        for (int i = 0; i < count; i++)
        {
            prev[i] = i - 1;
            next[i] = i + 1 < count ? i + 1 : -1;
            alive[i] = true;
        }
        PriorityQueue<(int Left, int Right, string Merged), long> queue = new();
        for (int i = 0; i + 1 < count; i++) TryEnqueue(queue, text, i, i + 1);
        while (queue.TryDequeue(out (int Left, int Right, string Merged) pair, out long _))
        {
            int left = pair.Left, right = pair.Right;
            if (!alive[left] || !alive[right] || next[left] != right) continue;
            if (!string.Equals(text[left] + text[right], pair.Merged, StringComparison.Ordinal)) continue;
            text[left] = pair.Merged;
            alive[right] = false;
            int after = next[right];
            next[left] = after;
            if (after >= 0) prev[after] = left;
            int before = prev[left];
            if (before >= 0) TryEnqueue(queue, text, before, left);
            if (after >= 0) TryEnqueue(queue, text, left, after);
        }
        symbols.Clear();
        for (int i = 0; i >= 0 && i < count; i = next[i]) symbols.Add(text[i]);
    }

    private void TryEnqueue(PriorityQueue<(int, int, string), long> queue, string[] text, int left, int right)
    {
        if (!_mergeRanks.TryGetValue((text[left], text[right]), out int rank)) return;
        queue.Enqueue((left, right, text[left] + text[right]), ((long)rank << 32) | (uint)left);
    }

    /// <summary>Decodes ids as the <c>Replace + ByteFallback + Fuse</c> decoder does, skipping special tokens: a run of <c>&lt;0xNN&gt;</c> pieces becomes the bytes
    /// they spell, or one U+FFFD per piece when those bytes are not valid UTF-8; every other piece is its text with <c>▁</c> read as a space.</summary>
    public string Decode(IReadOnlyList<int> ids) => Decode(ids, skipSpecial: true);

    /// <summary><see cref="Decode(IReadOnlyList{int})"/> with the choice of keeping special tokens' literals in the text.</summary>
    public string Decode(IReadOnlyList<int> ids, bool skipSpecial)
    {
        ArgumentNullException.ThrowIfNull(ids);
        StringBuilder text = new(ids.Count * 3);
        List<byte> run = [];
        void Flush()
        {
            if (run.Count == 0) return;
            try
            {
                text.Append(new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(run.ToArray()));
            }
            catch (DecoderFallbackException)
            {
                text.Append('�', run.Count);
            }
            run.Clear();
        }
        foreach (int id in ids)
        {
            if (id < 0 || id >= _tokens.Length) continue;
            if (_addedById.TryGetValue(id, out AddedToken? added) && added.Special && skipSpecial) continue;
            if (TryParseByteToken(_tokens[id], out byte raw)) { run.Add(raw); continue; }
            Flush();
            text.Append(_tokens[id].Replace(SpaceMeta, ' '));
        }
        Flush();
        // The Metaspace decoder strips the one space its prefix made.
        if (_prefix != MetaspacePrefix.None && text.Length > 0 && text[0] == ' ') text.Remove(0, 1);
        return text.ToString();
    }

    /// <inheritdoc/>
    public byte[]? TokenBytes(int id, bool includeSpecial)
    {
        if (id < 0 || id >= _tokens.Length) return [];
        if (_addedById.TryGetValue(id, out AddedToken? added) && added.Special)
            return includeSpecial ? Encoding.UTF8.GetBytes(added.Content) : [];
        if (TryParseByteToken(_tokens[id], out byte raw)) return [raw];
        return Encoding.UTF8.GetBytes(_tokens[id].Replace(SpaceMeta, ' '));
    }

    private static Dictionary<(string, string), int> ReadMerges(JsonElement model)
    {
        if (!model.TryGetProperty("merges", out JsonElement merges) || merges.ValueKind != JsonValueKind.Array)
            throw new InvalidOperationException("tokenizer.json has no 'model.merges' array.");
        Dictionary<(string, string), int> ranks = new(merges.GetArrayLength());
        int rank = 0;
        foreach (JsonElement entry in merges.EnumerateArray())
        {
            string left, right;
            if (entry.ValueKind == JsonValueKind.Array && entry.GetArrayLength() == 2)
            {
                left = entry[0].GetString()!;
                right = entry[1].GetString()!;
            }
            else if (entry.ValueKind == JsonValueKind.String)
            {
                string raw = entry.GetString()!;
                int space = raw.IndexOf(' ');
                if (space <= 0) throw new InvalidOperationException($"Unparseable merge entry at rank {rank}.");
                left = raw[..space];
                right = raw[(space + 1)..];
            }
            else
            {
                throw new InvalidOperationException($"Unexpected merge entry at rank {rank}.");
            }
            ranks.TryAdd((left, right), rank);
            rank++;
        }
        return ranks;
    }

    private static void ValidateNormalizer(JsonElement root)
    {
        if (!root.TryGetProperty("normalizer", out JsonElement normalizer) || normalizer.ValueKind != JsonValueKind.Object)
            throw new NotSupportedException("SentencePieceBpeTokenizer expects a Replace normalizer mapping ' ' to '▁'.");
        bool isReplace = normalizer.TryGetProperty("type", out JsonElement type) && type.GetString() == "Replace";
        bool fromSpace = normalizer.TryGetProperty("pattern", out JsonElement pattern)
            && pattern.TryGetProperty("String", out JsonElement patternString) && patternString.GetString() == " ";
        bool toMeta = normalizer.TryGetProperty("content", out JsonElement content) && content.GetString() == "▁";
        if (!isReplace || !fromSpace || !toMeta)
            throw new NotSupportedException("SentencePieceBpeTokenizer expects a Replace normalizer mapping ' ' to '▁'.");
    }

    /// <summary>Gemma's <c>Split(" ")</c> pre-tokenizer finds nothing to split once the normalizer has turned every space into <c>▁</c>.</summary>
    private static bool IsVestigialSplit(JsonElement pre) =>
        pre.ValueKind == JsonValueKind.Object && pre.TryGetProperty("type", out JsonElement type) && type.GetString() == "Split"
        && pre.TryGetProperty("pattern", out JsonElement pattern) && pattern.TryGetProperty("String", out JsonElement s) && s.GetString() == " ";

    private static bool TryParseByteToken(string token, out byte value)
    {
        value = 0;
        if (token.Length != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' || token[5] != '>') return false;
        return byte.TryParse(token.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out value);
    }
}
