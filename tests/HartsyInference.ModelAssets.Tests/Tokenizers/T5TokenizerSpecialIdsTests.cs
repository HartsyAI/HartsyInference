using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tokenizers;

/// <summary>A tokenizer created with its own end and padding ids, against the Pile-T5 reference in
/// <c>Fixtures/SentencePiece/pile_t5_ids.json</c>, made by <c>tools/tokenizers/dump_padded_tokenizer_ids.py</c> in
/// Docker from <c>fal/AuraFlow-v0.3/tokenizer</c> as diffusers calls it (Llama-fast, max length 256, padding to it),
/// next to raw sentencepiece on the same model, which is what ComfyUI runs.</summary>
public sealed class T5TokenizerSpecialIdsTests
{
    private const string PileSpiece = @"E:\Models\HartsyInference\Tokenizers\T5\pile_t5xl_spiece.model";
    private const string PileSpieceSha256 = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347";
    private const int CaseCount = 33;

    [Fact]
    public void DefaultIds_StayOneAndZero()
    {
        using T5Tokenizer tokenizer = new(DefaultMaxLength);
        int[] ids = tokenizer.Encode("a cat");
        int[] body = [.. tokenizer.EncodeRaw("a cat")];

        Assert.Equal(T5Tokenizer.EosTokenId, tokenizer.EndId);
        Assert.Equal(T5Tokenizer.PadTokenId, tokenizer.PaddingId);
        Assert.Equal([.. body, 1, .. Enumerable.Repeat(0, DefaultMaxLength - body.Length - 1)], ids);
        Assert.Equal(T5Tokenizer.CreateAttentionMask(ids), tokenizer.AttentionMask(ids));
    }

    [Fact]
    public void OwnIds_EndAndPadTheText_AndTheMaskCoversTextAndEnd()
    {
        string path = EmbeddedModelFile();
        try
        {
            using T5Tokenizer plain = new(path, 16);
            using T5Tokenizer own = new(path, 16, endId: 2, paddingId: 1);
            int[] body = [.. plain.EncodeRaw("a cat")];
            int[] ids = own.Encode("a cat");

            Assert.Equal(body, own.EncodeRaw("a cat"));
            Assert.Equal([.. body, 2, .. Enumerable.Repeat(1, 16 - body.Length - 1)], ids);
            Assert.Equal([.. Enumerable.Repeat(1, body.Length + 1), .. Enumerable.Repeat(0, 16 - body.Length - 1)],
                own.AttentionMask(ids));
            Assert.Equal(plain.Decode(plain.Encode("a cat")), own.Decode(ids));
            Assert.Throws<ArgumentException>(() => new T5Tokenizer(path, 16, endId: 1, paddingId: 1));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Fixture_IsPileT5AsDiffusersPadsIt()
    {
        JsonElement root = Fixture();

        Assert.Equal(2, root.GetProperty("end_id").GetInt32());
        Assert.Equal(1, root.GetProperty("padding_id").GetInt32());
        Assert.Equal(256, root.GetProperty("max_length").GetInt32());
        Assert.Equal(PileSpieceSha256, root.GetProperty("files").GetProperty("tokenizer.model").GetString());
        Assert.Equal(CaseCount, root.GetProperty("cases").GetArrayLength());
    }

    [PresentFileFact(PileSpiece)]
    public void PileT5_EncodesAsSentencePiece_AndAsDiffusersWhereTheTwoAgree()
    {
        using T5Tokenizer tokenizer = new(PileSpiece, 256, endId: 2, paddingId: 1);
        int agree = 0;
        foreach (JsonElement c in Fixture().GetProperty("cases").EnumerateArray())
        {
            string prompt = c.GetProperty("prompt").GetString()!;
            int[] diffusers = Ids(c.GetProperty("ids"));
            int[] sentencepiece = Ids(c.GetProperty("sentencepiece"));
            int[] text = sentencepiece.Length > 255 ? sentencepiece[..255] : sentencepiece;
            int[] expected = [.. text, 2, .. Enumerable.Repeat(1, 256 - text.Length - 1)];

            int[] ids = tokenizer.Encode(prompt);
            Assert.Equal(expected, ids);
            Assert.Equal(text.Length + 1, tokenizer.AttentionMask(ids).Sum());
            if (diffusers.SequenceEqual([.. text, 2]))
            {
                agree++;
            }
        }
        // The other four are where Llama-fast and sentencepiece disagree upstream: leading spaces and literal
        // special-token text.
        Assert.Equal(29, agree);
    }

    private const int DefaultMaxLength = 12;

    private static string EmbeddedModelFile()
    {
        string path = Path.Combine(Path.GetTempPath(), $"t5-special-ids-{Guid.NewGuid():N}.model");
        using Stream source = EmbeddedTokenizerResources.OpenT5Spiece();
        using FileStream target = File.Create(path);
        source.CopyTo(target);
        return path;
    }

    private static int[] Ids(JsonElement array) => [.. array.EnumerateArray().Select(e => e.GetInt32())];

    private static JsonElement Fixture()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "SentencePiece", "pile_t5_ids.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }
}
