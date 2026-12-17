using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Tokenizers;

public sealed class SpecialSplitEncoderTests
{
    /// <summary>Encodes a run of text to one id, <c>1000 + length</c>, so the ids show where the runs were cut.</summary>
    private sealed class RunTokenizer(params string[] literals) : ILlmTokenizer
    {
        public IReadOnlyList<string> SpecialLiterals { get; } = [.. literals.OrderByDescending(l => l.Length)];

        public int[] Encode(string text, bool addSpecial) => EncodeOrdinary(text);

        public int[] EncodeOrdinary(string text) => text.Length == 0 ? [] : [1000 + text.Length];

        public string Decode(IReadOnlyList<int> ids) => string.Empty;

        public int? SpecialId(string token) => null;

        public int? BosId => null;

        public int? EosId => null;

        public IReadOnlyList<int> StopIds => [];

        public string? BosToken => null;

        public string? EosToken => null;
    }

    [Fact]
    public void TextWithoutALiteral_IsOneRun()
    {
        Assert.Equal([1005], SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<|end|>"), "hello"));
    }

    [Fact]
    public void EveryLiteral_CutsTheText_AndIsEncodedAsTextOnItsOwn()
    {
        // "ab" + "<|end|>" (7) + "cd" + "<|end|>" + "<|end|>" + "e": five pieces plus the two adjacent literals.
        int[] ids = SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<|end|>"), "ab<|end|>cd<|end|><|end|>e");

        Assert.Equal([1002, 1007, 1002, 1007, 1007, 1001], ids);
    }

    [Fact]
    public void TheLongestLiteralWinsWhereTwoStartTogether()
    {
        int[] ids = SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<a>", "<a>b"), "x<a>by<a>");

        Assert.Equal([1001, 1004, 1001, 1003], ids);
    }

    [Fact]
    public void ATokenizerWithoutLiterals_EncodesTheWholeText()
    {
        Assert.Equal([1006], SpecialSplitEncoder.EncodeAsText(new RunTokenizer(), "a<b>cd"));
        Assert.Empty(SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<x>"), ""));
    }

    [Fact]
    public void ACancelledToken_StopsTheScan()
    {
        using CancellationTokenSource cts = new();
        cts.Cancel();

        Assert.Throws<OperationCanceledException>(() => SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<a>"), "x<a>y", cts.Token));
    }

    [Fact]
    public void ALongTextWithOneLiteral_IsCutOnlyThere()
    {
        string text = new string('q', 200_000) + "<a>" + new string('r', 3);

        int[] ids = SpecialSplitEncoder.EncodeAsText(new RunTokenizer("<a>", "<b>", "<c>d"), text);

        Assert.Equal([1000 + 200_000, 1003, 1003], ids);
    }
}
