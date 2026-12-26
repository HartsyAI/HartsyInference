using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Audio.Tests.Parity;

public sealed class FishThinkerToolRoundTests
{
    private const string Template = "AB{% for m in messages %}{{ m.content }}"
        + "{% if m.tool_calls %}{{ m.tool_calls[0].function.name }}{% endif %}{% endfor %}CD";
    private static readonly ToolDefinition Lookup = new() { Name = "lookup", JsonSchema = """{"type":"object"}""" };

    private static TextMessage Calls(params string[] ids) => new()
    {
        Role = TextRole.Assistant,
        Content = "m",
        ToolCalls = [.. ids.Select(id => new NativeToolCall { Id = id, Name = "lookup" })]
    };

    private static TextMessage Result(string id, string value = "A") => new()
    {
        Role = TextRole.Tool, Name = "lookup", Content = value, ToolCallId = id
    };

    [Fact]
    public void UsesOnlyCurrentOffersAndSnapshotsTheExchange()
    {
        List<TextMessage> messages = [Calls("a", "b"), Result("a"), Result("b"), Calls("c"), Result("c", "denied")];
        FishThinkerReplyOptions options = new FishThinkerReplyOptions().WithToolRound([Lookup], messages);
        messages.Clear();
        Assert.Contains("\"name\":\"lookup\"", Assert.Single(options.Tools).Json);
        Assert.Equal(5, options.ToolExchange.Count);
        Assert.Equal("denied", options.ToolExchange[^1].Content);
        Assert.Equal("b", options.ToolExchange[0].ToolCalls![1].Id);
        FishThinkerReplyOptions next = options.WithToolRound([], []);
        Assert.Empty(next.Tools);
        Assert.Empty(next.ToolExchange);
    }

    [Fact]
    public void RequiresOneOrderedResultPerDistinctCall()
    {
        Reject(Result("a"));
        Reject(Calls("a"));
        Reject(Calls("a"), Result("b"));
        Reject(Calls("a"), Result("a") with { Name = "other" });
        Reject(Calls("a"), Result("a") with { Role = TextRole.User });
        Reject(Calls("a"), Result("a"), Result("a"));
        Reject(Calls("a", "b"), Result("b"), Result("a"));
        Reject(Calls("a"), Result("a"), Calls("a"), Result("a"));
        Reject(Calls(""), Result(""));
        Reject(Calls("a") with { ToolCalls = [] }, Result("a"));

        static void Reject(params TextMessage[] items)
            => Assert.Throws<ArgumentException>(() => new FishThinkerReplyOptions().WithToolRound([Lookup], items));
    }

    [Theory]
    [Trait("Category", "SyntheticSmoke")]
    [InlineData("A")]
    [InlineData("denied")]
    [InlineData("FISH_AUDIO_INPUT plus result")]
    public void ToolMessagesFollowTheAudioAndMatchManualTokens(string value)
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu);
        FishThinkerSession session = fixture.Session;
        FishThinkerReplyTests.Tokens tokenizer = new();
        float[] samples = FishAudioFixture.TestSignal()[..16000];
        session.PrefillText([1, 2]);
        session.AppendPcm(samples, true);
        float[] logits = session.ForwardText(tokenizer.EncodeOrdinary("mlookup" + value + "CD"));
        int first = Array.IndexOf(logits, logits.Max());
        logits = session.ForwardText([first]);
        int second = Array.IndexOf(logits, logits.Max());
        int expectedPosition = session.Position;
        session.Reset();

        FishThinkerReplyService service = new(session, tokenizer, Template);
        FishThinkerReplyOptions options = new FishThinkerReplyOptions { MaxTokens = 2 }
            .WithToolRound([Lookup], [Calls("a"), Result("a", value)]);
        int position = 0;
        FishThinkerReply reply = service.Generate(FishThinkerReplyTests.Chunks(samples), options, _ => position = session.Position);
        Assert.Equal(expectedPosition, position);
        Assert.Equal(new string([(char)first, (char)second]), reply.Text);
        Assert.True(reply.ReachedTokenLimit);
        Assert.Empty(reply.Proposals);
        Assert.Equal(0, session.Position);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void RejectsATemplateThatDropsTheSpokenTurnBeforeReadingAudio()
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu);
        FishThinkerReplyService service = new(fixture.Session, new FishThinkerReplyTests.Tokens(), FishThinkerReplyTests.Template);
        FishThinkerReplyOptions options = new FishThinkerReplyOptions().WithToolRound([Lookup], [Calls("a"), Result("a")]);
        Assert.Throws<InvalidDataException>(() => service.Generate([], options));
        Assert.Equal(0, fixture.Session.Position);
    }
}
