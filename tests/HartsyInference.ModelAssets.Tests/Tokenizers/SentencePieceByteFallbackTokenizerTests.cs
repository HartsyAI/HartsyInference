using System.Text;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>The byte-piece lookup on hand-built SentencePiece model protos; the end-to-end ids are checked against
/// upstream sentencepiece in the MusicCoCa parity tests.</summary>
public sealed class SentencePieceByteFallbackTokenizerTests
{
    private const int Normal = 1;
    private const int Unknown = 2;
    private const int Control = 3;
    private const int Byte = 6;

    [Fact]
    public void FindFirstBytePiece_ReturnsTheIdOfByteZero()
    {
        List<(string, int)> pieces = [("<unk>", Unknown), ("<s>", Control), ("</s>", Control), .. BytePieces(),
            ("▁a", Normal)];

        Assert.Equal(3, SentencePieceByteFallbackTokenizer.FindFirstBytePiece(Model(pieces)));
    }

    [Fact]
    public void FindFirstBytePiece_RefusesAMissingOrMisorderedByteRun()
    {
        List<(string, int)> missing = [("<unk>", Unknown), .. BytePieces().Take(255)];
        List<(string, int)> swapped = [("<unk>", Unknown), .. BytePieces()];
        (swapped[5], swapped[6]) = (swapped[6], swapped[5]);

        Assert.Null(SentencePieceByteFallbackTokenizer.FindFirstBytePiece(Model(missing)));
        Assert.Null(SentencePieceByteFallbackTokenizer.FindFirstBytePiece(Model(swapped)));
        Assert.Null(SentencePieceByteFallbackTokenizer.FindFirstBytePiece(Model([("<unk>", Unknown)])));
    }

    private static IEnumerable<(string, int)> BytePieces() =>
        Enumerable.Range(0, 256).Select(b => ($"<0x{b:X2}>", Byte));

    /// <summary>A ModelProto with only its repeated <c>pieces</c> field (1): each piece is text (1), score (2) and
    /// type (3); a trailing trainer_spec (2) checks that other fields are skipped.</summary>
    private static byte[] Model(IEnumerable<(string Text, int Type)> pieces)
    {
        List<byte> model = [];
        foreach ((string text, int type) in pieces)
        {
            List<byte> piece = [];
            byte[] utf8 = Encoding.UTF8.GetBytes(text);
            piece.Add(0x0A);
            Varint(piece, utf8.Length);
            piece.AddRange(utf8);
            piece.Add(0x15);
            piece.AddRange(BitConverter.GetBytes(-1.5f));
            piece.Add(0x18);
            Varint(piece, type);
            model.Add(0x0A);
            Varint(model, piece.Count);
            model.AddRange(piece);
        }
        model.AddRange([0x12, 0x02, 0x18, 0x01]);
        return [.. model];
    }

    private static void Varint(List<byte> bytes, int value)
    {
        uint v = (uint)value;
        while (v >= 0x80)
        {
            bytes.Add((byte)(v | 0x80));
            v >>= 7;
        }
        bytes.Add((byte)v);
    }
}
