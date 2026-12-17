using System.Text.RegularExpressions;
using Microsoft.ML.Tokenizers;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>T5 SentencePiece tokenizer for SD3 and Flux text encoding. Wraps Microsoft.ML.Tokenizers SentencePieceTokenizer with T5-specific conventions (EOS token, space prefix, no BOS).</summary>
public sealed class T5Tokenizer : IDisposable
{
    /// <summary>Padding token ID (T5 pad_token_id = 0).</summary>
    public const int PadTokenId = 0;

    /// <summary>End-of-sequence token ID (T5 eos_token_id = 1, represents &lt;/s&gt;).</summary>
    public const int EosTokenId = 1;

    /// <summary>Unknown token ID (T5 unk_token_id = 2).</summary>
    public const int UnkTokenId = 2;

    /// <summary>Default max sequence length for SD3/Flux T5 encoding.</summary>
    public const int DefaultMaxLength = 77;

    private const string WordMarker = "\u2581";

    private static readonly Regex SpaceRuns = new(" {2,}", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    // Exactly one of the two is set. The byte-fallback wrapper is used for a unigram model with byte pieces, where
    // the library's byte-fallback ids are wrong; any other model uses the library's ids with unknown runs merged.
    private readonly SentencePieceTokenizer? _tokenizer;
    private readonly SentencePieceByteFallbackTokenizer? _byteFallback;
    private readonly SentencePieceIdOptions _options;
    // The id of the bare word-marker piece, which a text of one space encodes to under LeadingSpaceIsTheWordMarker.
    private readonly int _wordMarkerId;
    private readonly int _maxLength;

    /// <summary>The id <see cref="Encode"/> ends the text with: <see cref="EosTokenId"/> unless the model was
    /// created with its own.</summary>
    public int EndId { get; }

    /// <summary>The id <see cref="Encode"/> pads with: <see cref="PadTokenId"/> unless the model was created with its
    /// own.</summary>
    public int PaddingId { get; }

    /// <summary>The fixed window <see cref="Encode"/> pads to. Exposed because a caller building its own weighted
    /// id array has to pad it identically — a weight array shorter than the ids it describes shifts every emphasis.</summary>
    public int MaxLength => _maxLength;
    private int _disposed;

    /// <summary>Creates a T5 tokenizer using the canonical T5 SentencePiece protobuf embedded in this assembly. Same vocabulary as T5-base / T5-small / T5-XXL — the encoder model size differs but the tokenizer is identical. Use the path/stream overloads only if you need to override with a non-standard SentencePiece model.</summary>
    /// <param name="maxLength">Maximum sequence length. Default: 77 (matches the CLIP context window — Flux and SD3 typically pass 256 or 512 instead).</param>
    public T5Tokenizer(int maxLength = DefaultMaxLength)
        : this(ReadPatched(EmbeddedTokenizerResources.OpenT5Spiece, owns: true), maxLength, options: null)
    {
    }

    /// <summary>Creates a tokenizer over the embedded umT5 multilingual SentencePiece (256k vocab, <c>google/umt5-xxl</c>). Required for Wan-Video conditioning — the base T5 spiece produces out-of-vocabulary IDs against a umT5-XXL encoder.</summary>
    /// <param name="maxLength">Maximum sequence length. Default: 512 (Wan's umT5 context).</param>
    /// <param name="options">Which implementation's ids to follow; the default is the model file's own
    /// (sentencepiece). A model whose upstream loads the Hugging Face <c>tokenizer.json</c> passes
    /// <see cref="SentencePieceIdOptions.HuggingFaceFast"/>.</param>
    public static T5Tokenizer CreateUmt5(int maxLength = 512, SentencePieceIdOptions? options = null)
    {
        using Stream stream = EmbeddedTokenizerResources.OpenUmt5Spiece();
        return new T5Tokenizer(ReadPatched(() => stream, owns: false), maxLength, options);
    }

    /// <summary>Creates a T5 tokenizer from a SentencePiece .model file.</summary>
    /// <param name="modelPath">Path to the SentencePiece .model protobuf file.</param>
    /// <param name="maxLength">Maximum sequence length. Default: 77.</param>
    public T5Tokenizer(string modelPath, int maxLength = DefaultMaxLength)
        : this(ReadPatched(() => File.OpenRead(modelPath), owns: true), maxLength, options: null)
    {
    }

    /// <summary>Creates a tokenizer from a SentencePiece .model file whose vocabulary puts the end and padding pieces
    /// at other ids than T5's 1 and 0.</summary>
    /// <param name="modelPath">Path to the SentencePiece .model protobuf file.</param>
    /// <param name="maxLength">Maximum sequence length.</param>
    /// <param name="endId">The id <see cref="Encode"/> ends the text with.</param>
    /// <param name="paddingId">The id <see cref="Encode"/> pads with; <see cref="AttentionMask"/> masks it.</param>
    public T5Tokenizer(string modelPath, int maxLength, int endId, int paddingId)
        : this(ReadPatched(() => File.OpenRead(modelPath), owns: true), maxLength, options: null, endId, paddingId)
    {
    }

    /// <summary>Creates a T5 tokenizer from a stream.</summary>
    /// <param name="modelStream">Stream containing the SentencePiece .model protobuf.</param>
    /// <param name="maxLength">Maximum sequence length. Default: 77.</param>
    public T5Tokenizer(Stream modelStream, int maxLength = DefaultMaxLength)
        : this(ReadPatched(() => modelStream, owns: false), maxLength, options: null)
    {
    }

    private T5Tokenizer(byte[] patchedModel, int maxLength, SentencePieceIdOptions? options, int endId = EosTokenId,
        int paddingId = PadTokenId)
    {
        if (endId == paddingId)
        {
            throw new ArgumentException("The end and padding ids must differ: the attention mask tells them apart.",
                nameof(paddingId));
        }
        EndId = endId;
        PaddingId = paddingId;
        _options = options ?? SentencePieceIdOptions.ModelFile;
        _byteFallback = SentencePieceByteFallbackTokenizer.TryCreate(patchedModel);
        if (_byteFallback is null)
        {
            using MemoryStream stream = new(patchedModel, writable: false);
            _tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false, addEndOfSentence: false)
                ?? throw new InvalidOperationException("Failed to create SentencePiece tokenizer.");
        }
        _maxLength = maxLength;
        _wordMarkerId = TryGetPieceId(WordMarker, out int marker) ? marker : -1;
    }

    /// <summary>Tokenizes text into token IDs with T5 conventions. Appends EOS, pads to maxLength.</summary>
    /// <param name="text">Input text to tokenize.</param>
    /// <returns>Array of token IDs with length maxLength.</returns>
    public int[] Encode(string text)
    {
        ThrowIfDisposed();

        // T5 adds a space prefix to all input (SentencePiece convention)
        IReadOnlyList<int> tokenIds = EncodeIds(text);

        // Build final sequence: [...tokens..., EOS, PAD, PAD, ...]
        int[] result = new int[_maxLength];

        int maxTokens = _maxLength - 1; // Reserve one slot for EOS
        int tokenCount = Math.Min(tokenIds.Count, maxTokens);

        for (int i = 0; i < tokenCount; i++)
        {
            result[i] = tokenIds[i];
        }

        result[tokenCount] = EndId;

        // Fill remaining with pad tokens
        for (int i = tokenCount + 1; i < _maxLength; i++)
        {
            result[i] = PaddingId;
        }

        return result;
    }

    /// <summary>Tokenizes text and returns just the token IDs without padding or EOS.</summary>
    public IReadOnlyList<int> EncodeRaw(string text)
    {
        ThrowIfDisposed();
        return EncodeIds(text);
    }

    /// <summary>Decodes token IDs back to text.</summary>
    public string Decode(ReadOnlySpan<int> tokenIds)
    {
        ThrowIfDisposed();

        // Filter out PAD and EOS tokens
        List<int> filtered = new List<int>(tokenIds.Length);
        for (int i = 0; i < tokenIds.Length; i++)
        {
            int id = tokenIds[i];
            if (id != PaddingId && id != EndId)
            {
                filtered.Add(id);
            }
        }

        return _byteFallback?.Decode(filtered) ?? _tokenizer!.Decode(filtered) ?? string.Empty;
    }

    private IReadOnlyList<int> EncodeIds(string text)
    {
        if (_options.CollapseSpaceRuns)
        {
            text = SpaceRuns.Replace(text, " ");
        }
        if (_options.LeadingSpaceIsTheWordMarker && text.StartsWith(' ') && _wordMarkerId >= 0)
        {
            if (text.Length == 1)
            {
                return [_wordMarkerId];
            }
            // sentencepiece prepends its own marker, so drop the space that already is one.
            text = text[1..];
        }
        IReadOnlyList<int> ids = _byteFallback is null
            ? _tokenizer!.EncodeToIds(text)
            : _byteFallback.EncodeToIds(text);
        // sentencepiece covers a run of characters no piece has with one unknown piece, and the library gives one per
        // character, so its ids always merge; a byte-fallback model merges only when its options ask (a Hugging Face
        // fast tokenizer without byte fallback), keeping sentencepiece's byte pieces otherwise.
        return _byteFallback is null || _options.OneUnknownPerRun ? OneUnknownPerRun(ids) : ids;
    }

    /// <summary>Replaces each run of unknown ids, and of byte-fallback ids on a byte-fallback model, with one unknown
    /// id.</summary>
    private List<int> OneUnknownPerRun(IReadOnlyList<int> ids)
    {
        int unknown = _byteFallback?.UnknownId ?? _tokenizer!.UnknownId;
        List<int> result = new(ids.Count);
        bool inRun = false;
        foreach (int id in ids)
        {
            bool isUnknown = id == unknown || (_byteFallback?.IsBytePiece(id) ?? false);
            if (!isUnknown || !inRun)
            {
                result.Add(isUnknown ? unknown : id);
            }
            inRun = isUnknown;
        }
        return result;
    }

    private bool TryGetPieceId(string piece, out int id)
    {
        if (_byteFallback is not null)
        {
            return _byteFallback.TryGetPieceId(piece, out id);
        }
        return _tokenizer!.Vocabulary.TryGetValue(piece, out id);
    }

    /// <summary>The model bytes with <see cref="PatchT5ProtobufStream"/> applied.</summary>
    private static byte[] ReadPatched(Func<Stream> open, bool owns)
    {
        Stream source = open();
        try
        {
            return PatchT5ProtobufStream(source).ToArray();
        }
        finally
        {
            if (owns)
            {
                source.Dispose();
            }
        }
    }

    /// <summary>The attention mask of ids this tokenizer padded: 1 for the text and its end id, 0 for
    /// <see cref="PaddingId"/>. Same as <see cref="CreateAttentionMask"/> for T5's own ids.</summary>
    public int[] AttentionMask(ReadOnlySpan<int> tokenIds)
    {
        int[] mask = new int[tokenIds.Length];
        for (int i = 0; i < tokenIds.Length; i++)
        {
            mask[i] = tokenIds[i] != PaddingId ? 1 : 0;
        }
        return mask;
    }

    /// <summary>Creates an attention mask for the encoded tokens (1 for real tokens, 0 for padding id
    /// <see cref="PadTokenId"/>).</summary>
    public static int[] CreateAttentionMask(ReadOnlySpan<int> tokenIds)
    {
        int[] mask = new int[tokenIds.Length];
        for (int i = 0; i < tokenIds.Length; i++)
        {
            mask[i] = tokenIds[i] != PadTokenId ? 1 : 0;
        }
        return mask;
    }

    /// <summary>Patches T5 SentencePiece protobuf to work around bos_id=-1 causing IndexOutOfRangeException in Microsoft.ML.Tokenizers. T5 models set bos_id=-1 in TrainerSpec meaning "no BOS token", but the library interprets -1 as a vocabulary index.</summary>
    internal static MemoryStream PatchT5ProtobufStream(Stream source)
    {
        MemoryStream ms = new MemoryStream();
        source.CopyTo(ms);
        byte[] data = ms.GetBuffer();
        long length = ms.Length;

        // Find protobuf field tag for TrainerSpec.bos_id (field 41, wire type 0 = varint)
        // Tag encoding: (41 << 3) | 0 = 328 → varint bytes 0xC8, 0x02
        // Value -1 as varint: 0xFF 0xFF 0xFF 0xFF 0xFF 0xFF 0xFF 0xFF 0xFF 0x01 (10 bytes)
        // Patch: rename field 41 to unused field 99 → (99 << 3) | 0 = 792 → 0x98, 0x06
        for (long i = 0; i < length - 11; i++)
        {
            if (data[i] == 0xC8 && data[i + 1] == 0x02 &&
                data[i + 2] == 0xFF && data[i + 3] == 0xFF &&
                data[i + 4] == 0xFF && data[i + 5] == 0xFF &&
                data[i + 6] == 0xFF && data[i + 7] == 0xFF &&
                data[i + 8] == 0xFF && data[i + 9] == 0xFF &&
                data[i + 10] == 0xFF && data[i + 11] == 0x01)
            {
                data[i] = 0x98;
                data[i + 1] = 0x06;
                break;
            }
        }

        ms.Position = 0;
        return ms;
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(T5Tokenizer));
    }

    /// <summary>Disposes the underlying tokenizer resources.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            if (_tokenizer is IDisposable disposable)
            {
                disposable.Dispose();
            }
        }
    }
}
