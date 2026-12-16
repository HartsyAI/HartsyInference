using System.Text;
using HartsyInference.ModelAssets.Onnx;
using Microsoft.ML.Tokenizers;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>A SentencePiece model encoded by Microsoft.ML.Tokenizers, with byte-fallback ids taken from the model's own
/// <c>&lt;0x00&gt;</c>..<c>&lt;0xFF&gt;</c> pieces. Microsoft.ML.Tokenizers 2.0 places a unigram model's byte pieces at
/// a fixed id offset instead of where the model stores them, so for a model whose byte pieces sit elsewhere
/// (MusicCoCa's start at id 3) every byte-fallback id comes out shifted onto an unrelated piece. Normalization and
/// segmentation are the library's; only the ids of the characters it covers with bytes are rebuilt from the normalized
/// text.</summary>
public sealed class SentencePieceByteFallbackTokenizer
{
    private const int PiecesField = 1;
    private const int PieceTextField = 1;
    private const int PieceTypeField = 3;
    private const int ByteType = 6;
    private const int ByteCount = 256;

    private readonly SentencePieceTokenizer _tokenizer;

    private SentencePieceByteFallbackTokenizer(SentencePieceTokenizer tokenizer, int firstBytePieceId)
    {
        _tokenizer = tokenizer;
        FirstBytePieceId = firstBytePieceId;
    }

    /// <summary>The id of the <c>&lt;0x00&gt;</c> piece; byte <c>b</c> is id <c>FirstBytePieceId + b</c>.</summary>
    public int FirstBytePieceId { get; }

    /// <summary>Loads a SentencePiece <c>.model</c> file. No BOS or EOS is added.</summary>
    /// <exception cref="InvalidDataException">The model has no contiguous run of 256 byte pieces.</exception>
    public static SentencePieceByteFallbackTokenizer Load(string modelPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        byte[] model = File.ReadAllBytes(modelPath);
        int firstByte = FindFirstBytePiece(model)
            ?? throw new InvalidDataException($"'{modelPath}' has no <0x00>..<0xFF> byte pieces to fall back on.");
        using MemoryStream stream = new(model, writable: false);
        SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false,
            addEndOfSentence: false) ?? throw new InvalidDataException($"'{modelPath}' is not a SentencePiece model.");
        return new SentencePieceByteFallbackTokenizer(tokenizer, firstByte);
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
