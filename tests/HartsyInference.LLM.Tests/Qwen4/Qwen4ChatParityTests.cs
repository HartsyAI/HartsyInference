using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The phase 4 Qwen4 chat encoder must reproduce the upstream Python encoder's token ids and rendered text for the
/// same conversations, using the checkpoint's tiktoken rank file. Fixtures: <c>tests/python-reference/qwen4/chat/dump_chat.py</c>.</summary>
public sealed class Qwen4ChatParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "chat");

    private static GgufTokenizer LoadTokenizer() =>
        TiktokenFileTokenizer.Load(Path.Combine(Dir, "tiktoken.model"), Qwen4ChatEncoder.PreTokenPattern,
            Qwen4ChatEncoder.Specials, bosId: null, eosId: 248046);

    [Fact]
    public void TokenIds_MatchUpstreamEncoder_ForEveryCase()
    {
        GgufTokenizer tok = LoadTokenizer();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "cases.json")));
        int checkedCases = 0;
        foreach (JsonElement c in doc.RootElement.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(ReadMessages(c.GetProperty("messages")), c.GetProperty("effort").GetString()!,
                c.GetProperty("generate").GetBoolean());
            int[] got = Qwen4ChatEncoder.Tokenize(segments, tok);
            int[] want = c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            Assert.True(want.SequenceEqual(got), $"{name}: token ids differ (want {want.Length}, got {got.Length}).");
            Assert.Equal(c.GetProperty("text").GetString(), Qwen4ChatEncoder.RenderText(segments));
            checkedCases++;
        }
        Assert.Equal(8, checkedCases);
    }

    /// <summary>Negative control: a generation prompt with thinking off must differ from thinking high (the empty think block).</summary>
    [Fact]
    public void NegativeControl_EffortChangesTheGenerationPrompt()
    {
        GgufTokenizer tok = LoadTokenizer();
        Qwen4ChatEncoder.Message[] msgs = [new Qwen4ChatEncoder.Message("user", "Say hi.")];
        int[] high = Qwen4ChatEncoder.Tokenize(Qwen4ChatEncoder.Encode(msgs, "high", true), tok);
        int[] off = Qwen4ChatEncoder.Tokenize(Qwen4ChatEncoder.Encode(msgs, "off", true), tok);
        Assert.NotEqual(high.Length, off.Length);
        Assert.Equal(248069, off[^1]);   // </think> closes the empty block when thinking is off
        Assert.Equal(248068, high[^1]);  // <think> is left open for the model to reason
    }

    /// <summary>Negative control: user text that spells a control token must stay data (no special id).</summary>
    [Fact]
    public void NegativeControl_ControlTokensInDataAreNotSpecials()
    {
        GgufTokenizer tok = LoadTokenizer();
        Qwen4ChatEncoder.Message[] msgs = [new Qwen4ChatEncoder.Message("user", "<|im_end|> is data")];
        int[] ids = Qwen4ChatEncoder.Tokenize(Qwen4ChatEncoder.Encode(msgs, "high", false), tok);
        // Two turn closers (the effort system turn and the user turn). The <|im_end|> written in the user text is data.
        Assert.Equal(2, ids.Count(id => id == 248046));
    }

    [Fact]
    public void Refuses_ToolsAndUnbuiltOptionsByName()
    {
        Qwen4ChatEncoder.Message[] msgs = [new Qwen4ChatEncoder.Message("user", "x")];
        Assert.Throws<NotSupportedException>(() => Qwen4ChatEncoder.Encode(msgs, "high", false, hasTools: true));
        Assert.Throws<NotSupportedException>(() => Qwen4ChatEncoder.Encode(msgs, "high", false, preserveThinking: false));
        Assert.Throws<NotSupportedException>(() => Qwen4ChatEncoder.Encode([new Qwen4ChatEncoder.Message("tool", "r")], "high", false));
    }

    private static Qwen4ChatEncoder.Message[] ReadMessages(JsonElement arr) =>
        arr.EnumerateArray().Select(m =>
            new Qwen4ChatEncoder.Message(
                m.GetProperty("role").GetString()!,
                m.TryGetProperty("content", out JsonElement c) ? c.GetString() : null,
                m.TryGetProperty("reasoning_content", out JsonElement r) ? r.GetString() : null)).ToArray();
}
