using HartsyInference.LLM.Models.Dexter1;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The prompt and marker ids of a Dexter-1 prefix, over a tokenizer that records what it is asked to encode. The ids against the
/// checkpoint's own tokenizer are checked by the real-weights test in Engine.Tests.</summary>
public sealed class DexterPromptTokenizerTests
{
    private sealed class RecordingTokenizer : ILlmTokenizer
    {
        public readonly List<(string Text, bool Special)> Calls = [];
        public Dictionary<string, int> Specials { get; } = new() { ["<|vision_start|>"] = 900, ["<|vision_end|>"] = 901 };

        public int[] Encode(string text, bool addSpecial)
        {
            Calls.Add((text, addSpecial));
            return text.Select(c => (int)c).ToArray();
        }

        public int[] EncodeOrdinary(string text) =>
            throw new InvalidOperationException("The prompt must go through Encode with special tokens parsed.");
        public string Decode(IReadOnlyList<int> ids) => throw new NotSupportedException();
        public int? SpecialId(string token) => Specials.TryGetValue(token, out int id) ? id : null;
        public int? BosId => null;
        public int? EosId => null;
        public IReadOnlyList<int> StopIds => [];
        public string? BosToken => null;
        public string? EosToken => null;
    }

    [Fact]
    public void Task_AddsOneNewlineWhenMissingAndNoneWhenPresent()
    {
        RecordingTokenizer inner = new();
        DexterPromptTokenizer tokenizer = new(inner);
        Assert.Equal("ab\n".Select(c => (int)c), tokenizer.Task("ab"));
        Assert.Equal("ab\n".Select(c => (int)c), tokenizer.Task("ab\n"));
        Assert.All(inner.Calls, call => Assert.Equal("ab\n", call.Text));
        Assert.All(inner.Calls, call => Assert.True(call.Special));
    }

    [Fact]
    public void Task_RefusesAnEmptyText() => Assert.Throws<ArgumentException>(() => new DexterPromptTokenizer(new RecordingTokenizer()).Task("  "));

    [Fact]
    public void VisionIds_ComeFromTheTokenizerAndAMissingOneIsRefusedByName()
    {
        DexterPromptTokenizer tokenizer = new(new RecordingTokenizer());
        Assert.Equal((900, 901), (tokenizer.VisionStartId, tokenizer.VisionEndId));
        RecordingTokenizer without = new();
        without.Specials.Remove("<|vision_end|>");
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => new DexterPromptTokenizer(without));
        Assert.Contains("<|vision_end|>", error.Message);
    }

    [Fact]
    public void Marker_IsEncodedOncePerTextAndMatchesTheTimestampFormat()
    {
        RecordingTokenizer inner = new();
        DexterPromptTokenizer tokenizer = new(inner);
        string text = DexterTimestamp.Format(1.5);
        Assert.Equal("<1.50 seconds>", text);
        Assert.Same(tokenizer.Marker(text), tokenizer.Marker(text));
        Assert.Single(inner.Calls);
    }

    [Fact]
    public void LayoutBuilder_UsesTheTokenizersVisionIdsAndMarkers()
    {
        RecordingTokenizer inner = new();
        DexterPromptTokenizer tokenizer = new(inner);
        DexterPrefixLayoutBuilder builder = tokenizer.LayoutBuilder(DexterPrefixLayoutTests.Tiny);
        DexterPrefixLayout layout = builder.Build(new DexterLayoutInputs
        {
            PromptIds = tokenizer.Task("go"),
            RowTimes = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            CursorUnitXy = [0.1f, 0.1f, 0.9f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 1f, 0f],
            FrameRows = 2, FrameCols = 2, FoveaRows = 1, FoveaCols = 2, FoveaBox = [0.5f, 0f, 0.5f, 0.5f],
        });
        Assert.Contains(900, layout.TextIds);
        Assert.Contains(901, layout.TextIds);
        Assert.Contains(inner.Calls, call => call.Text.EndsWith(" seconds>", StringComparison.Ordinal));
    }
}
