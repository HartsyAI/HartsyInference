using System.Text;
using HartsyInference.ModelAssets.Onnx;
using Microsoft.ML.Tokenizers;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>A SentencePiece model encoded by Microsoft.ML.Tokenizers, with byte-fallback ids taken from the model's own
/// <c>&lt;0x00&gt;</c>..<c>&lt;0xFF&gt;</c> pieces. For a unigram model, Microsoft.ML.Tokenizers 2.0 does not give
/// byte-fallback ids where the model stores its byte pieces (in the models measured they came out 255 higher), so
/// every byte-fallback id lands on an unrelated piece. Normalization and segmentation are the library's; only
/// the ids of the characters it covers with bytes are rebuilt from the normalized text. The library's BPE path takes
/// byte ids from the model, so only unigram models need this.</summary>
public sealed class SentencePieceByteFallbackTokenizer
{
    private const int PiecesField = 1;
    private const int TrainerSpecField = 2;
    private const int ModelTypeField = 3;
    // TrainerSpec.ModelType: UNIGRAM = 1 is also the default when the field is absent.
    private const int UnigramModelType = 1;
    private const int PieceTextField = 1;
    private const int PieceTypeField = 3;
    private const int NormalType = 1;
    private const int UnknownType = 2;
    private const int UserDefinedType = 4;
    private const int ByteType = 6;
    private const int ByteCount = 256;
    private const char SpaceMarker = '\u2581';
    // SentencePiece decodes the unknown piece to this, not to its own text.
    private const string UnknownSurface = " \u2047 ";

    private readonly SentencePieceTokenizer _tokenizer;
    private readonly string[] _surfaces;

    private SentencePieceByteFallbackTokenizer(SentencePieceTokenizer tokenizer, int firstBytePieceId, string[] surfaces)
    {
        _tokenizer = tokenizer;
        FirstBytePieceId = firstBytePieceId;
        _surfaces = surfaces;
    }

    /// <summary>The id of the <c>&lt;0x00&gt;</c> piece; byte <c>b</c> is id <c>FirstBytePieceId + b</c>.</summary>
    public int FirstBytePieceId { get; }

    /// <summary>The id of the unknown piece.</summary>
    public int UnknownId => _tokenizer.UnknownId;

    /// <summary>True for the id of one of the 256 byte pieces.</summary>
    public bool IsBytePiece(int id) => (uint)(id - FirstBytePieceId) < ByteCount;

    /// <summary>The id of the piece spelled <paramref name="piece"/>, if the vocabulary has it.</summary>
    public bool TryGetPieceId(string piece, out int id) => _tokenizer.Vocabulary.TryGetValue(piece, out id);

    /// <summary>Loads a SentencePiece <c>.model</c> file. No BOS or EOS is added.</summary>
    /// <exception cref="InvalidDataException">The model is not a unigram model with a contiguous run of 256 byte
    /// pieces.</exception>
    public static SentencePieceByteFallbackTokenizer Load(string modelPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        return TryCreate(File.ReadAllBytes(modelPath)) ?? throw new InvalidDataException(
            $"'{modelPath}' is not a unigram model with <0x00>..<0xFF> byte pieces to fall back on.");
    }

    /// <summary>Wraps a SentencePiece model proto. No BOS or EOS is added.</summary>
    /// <param name="model">The <c>.model</c> bytes, as the library accepts them.</param>
    /// <returns>Null when the library's ids need no correction: the model is not a unigram model, or it has no
    /// contiguous run of 256 byte pieces to fall back on.</returns>
    /// <exception cref="InvalidDataException">The library cannot read the model.</exception>
    public static SentencePieceByteFallbackTokenizer? TryCreate(byte[] model)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!IsUnigram(model) || FindFirstBytePiece(model) is not int firstByte)
        {
            return null;
        }
        using MemoryStream stream = new(model, writable: false);
        SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false,
            addEndOfSentence: false) ?? throw new InvalidDataException("The bytes are not a SentencePiece model.");
        return new SentencePieceByteFallbackTokenizer(tokenizer, firstByte, Surfaces(model));
    }

    /// <summary>The piece ids of <paramref name="text"/>, as SentencePiece's <c>EncodeAsIds</c>.</summary>
    /// <exception cref="InvalidOperationException">The library's byte-fallback tokens do not line up with the
    /// characters they stand for, so the ids cannot be rebuilt safely.</exception>
    public int[] EncodeToIds(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        IReadOnlyList<EncodedToken> tokens = _tokenizer.EncodeToTokens(text, out string? normalized);
        string surface = normalized ?? text;
        List<int> ids = new(tokens.Count);
        int t = 0;
        while (t < tokens.Count)
        {
            EncodedToken token = tokens[t];
            string slice = surface[token.Offset];
            if (slice.Length == 0 || string.Equals(token.Value, slice, StringComparison.Ordinal))
            {
                ids.Add(token.Id);
                t++;
                continue;
            }
            // A character no piece covers: the library emits one token spanning it and one empty token per further
            // UTF-8 byte; the ids are its bytes' pieces.
            byte[] bytes = Encoding.UTF8.GetBytes(slice);
            int end = t + 1;
            while (end < tokens.Count && tokens[end].Offset.Start.Value == token.Offset.End.Value
                && tokens[end].Offset.End.Value == token.Offset.End.Value)
            {
                end++;
            }
            if (end - t != bytes.Length)
            {
                throw new InvalidOperationException($"SentencePiece byte fallback for '{slice}' gave {end - t} tokens, "
                    + $"not one per UTF-8 byte ({bytes.Length}); the ids cannot be rebuilt.");
            }
            foreach (byte b in bytes)
            {
                ids.Add(FirstBytePieceId + b);
            }
            t = end;
        }
        return [.. ids];
    }

    /// <summary>The text of <paramref name="ids"/>, as SentencePiece's <c>DecodeIds</c>: byte pieces become their
    /// bytes, other pieces their text with the space marker as a space, control and unused pieces nothing, and the
    /// leading space the encoder adds is dropped. Ids outside the vocabulary are skipped.</summary>
    public string Decode(IEnumerable<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        List<byte> utf8 = [];
        foreach (int id in ids)
        {
            if (IsBytePiece(id))
            {
                utf8.Add((byte)(id - FirstBytePieceId));
            }
            else if ((uint)id < (uint)_surfaces.Length)
            {
                utf8.AddRange(Encoding.UTF8.GetBytes(_surfaces[id]));
            }
        }
        string text = Encoding.UTF8.GetString([.. utf8]);
        return _tokenizer.AddDummyPrefix && text.StartsWith(' ') ? text[1..] : text;
    }

    /// <summary>True unless the model's trainer spec names a model type other than unigram.</summary>
    internal static bool IsUnigram(ReadOnlySpan<byte> model)
    {
        ProtoReader reader = new(model);
        while (reader.TryReadTag(out int field, out int wire))
        {
            if (field != TrainerSpecField || wire != ProtoReader.WireLengthDelimited)
            {
                reader.Skip(wire);
                continue;
            }
            (int offset, int length) = reader.ReadLengthDelimited();
            ProtoReader spec = new(model, offset, offset + length);
            while (spec.TryReadTag(out int specField, out int specWire))
            {
                if (specField == ModelTypeField && specWire == ProtoReader.WireVarint)
                {
                    return (int)spec.ReadVarint() == UnigramModelType;
                }
                spec.Skip(specWire);
            }
        }
        return true;
    }

    /// <summary>What each piece decodes to, by id (byte pieces are handled apart).</summary>
    private static string[] Surfaces(ReadOnlySpan<byte> model)
    {
        List<string> surfaces = [];
        ProtoReader reader = new(model);
        while (reader.TryReadTag(out int field, out int wire))
        {
            if (field != PiecesField || wire != ProtoReader.WireLengthDelimited)
            {
                reader.Skip(wire);
                continue;
            }
            (int offset, int length) = reader.ReadLengthDelimited();
            (string text, int type) = ReadPiece(model, offset, length);
            surfaces.Add(type switch
            {
                NormalType or UserDefinedType => text.Replace(SpaceMarker, ' '),
                UnknownType => UnknownSurface,
                _ => string.Empty,
            });
        }
        return [.. surfaces];
    }

    /// <summary>The id of the <c>&lt;0x00&gt;</c> piece when it starts 256 byte pieces in byte order, else
    /// null.</summary>
    internal static int? FindFirstBytePiece(ReadOnlySpan<byte> model)
    {
        ProtoReader reader = new(model);
        int index = 0;
        int? first = null;
        while (reader.TryReadTag(out int field, out int wire))
        {
            if (field != PiecesField || wire != ProtoReader.WireLengthDelimited)
            {
                reader.Skip(wire);
                continue;
            }
            (int offset, int length) = reader.ReadLengthDelimited();
            (string text, int type) = ReadPiece(model, offset, length);
            if (type == ByteType)
            {
                first ??= index;
                string expected = $"<0x{index - first.Value:X2}>";
                if (!string.Equals(text, expected, StringComparison.Ordinal))
                {
                    return null;
                }
            }
            index++;
        }
        return first is int start && Count(model, ByteType) == ByteCount ? start : null;
    }

    private static int Count(ReadOnlySpan<byte> model, int wantedType)
    {
        ProtoReader reader = new(model);
        int count = 0;
        while (reader.TryReadTag(out int field, out int wire))
        {
            if (field != PiecesField || wire != ProtoReader.WireLengthDelimited)
            {
                reader.Skip(wire);
                continue;
            }
            (int offset, int length) = reader.ReadLengthDelimited();
            if (ReadPiece(model, offset, length).Type == wantedType)
            {
                count++;
            }
        }
        return count;
    }

    private static (string Text, int Type) ReadPiece(ReadOnlySpan<byte> model, int offset, int length)
    {
        ProtoReader piece = new(model, offset, offset + length);
        string text = string.Empty;
        // SentencePiece's default piece type is NORMAL (1).
        int type = 1;
        while (piece.TryReadTag(out int field, out int wire))
        {
            if (field == PieceTextField && wire == ProtoReader.WireLengthDelimited)
            {
                text = piece.ReadString();
            }
            else if (field == PieceTypeField && wire == ProtoReader.WireVarint)
            {
                type = (int)piece.ReadVarint();
            }
            else
            {
                piece.Skip(wire);
            }
        }
        return (text, type);
    }
}
