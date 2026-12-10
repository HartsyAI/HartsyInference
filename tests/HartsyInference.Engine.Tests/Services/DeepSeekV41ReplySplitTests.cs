using System.Text;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A DeepSeek-V4.1 reply through the engine's parser wiring: a request without a stream (the API's non-streamed reply) must come back with the
/// same content and reasoning as the streamed one, not the raw decode that still holds the reasoning.</summary>
public sealed class DeepSeekV41ReplySplitTests
{
    private static readonly IChatTemplate Template = new ChatTemplateEncoderAdapter(new DeepSeekV41Encoder());

    [Fact]
    public void ThinkingReply_NonStreamedEqualsStreamed_ReasoningReportedOnce()
    {
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "2+2?" }], EnableThinking = true };
        int[] reply = Reply("Add them.", "</think>", "4");

        Outcome streamed = Run(request, reply, streamed: true);
        Outcome plain = Run(request, reply, streamed: false);

        Assert.Equal(("Add them.", "4"), (plain.Reasoning, plain.Content));
        Assert.Equal(streamed, plain);
        Assert.DoesNotContain("Add them.", plain.Content);
    }

    [Fact]
    public void ThinkingOff_TheWholeReplyIsTheAnswer_StreamedOrNot()
    {
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "2+2?" }], EnableThinking = false };
        int[] reply = Reply("4");

        Outcome plain = Run(request, reply, streamed: false);

        Assert.Equal(("", "4"), (plain.Reasoning, plain.Content));
        Assert.Equal(Run(request, reply, streamed: true), plain);
    }

    private sealed record Outcome(string Reasoning, string Content);

    private static Outcome Run(TextRequest request, int[] reply, bool streamed)
    {
        DeepSeekTokenizer tok = new();
        GenerationRequest genRequest = TextService.BuildRequest(request, rawCompletion: false, tok);
        IOutputParser parser = TextService.ParserFor(Template, tok, genRequest, request, rawCompletion: false, streamed, literalIds: null)
            ?? throw new InvalidOperationException("no parser for a DeepSeek-V4.1 reply");
        List<ParsedEvent> events = [];
        foreach (int id in reply) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        // The engine reports FinalText as content and the parser's reasoning as reasoning; the stream carries the same two texts as deltas.
        string content = TextService.FinalText(parser, tok.Decode(reply));
        if (streamed)
        {
            Assert.Equal(content, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
            Assert.Equal(parser.Result.Reasoning, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ReasoningDelta).Select(e => e.Text)));
        }
        return new Outcome(parser.Result.Reasoning, content);
    }

    /// <summary>Token ids of a reply: each piece is a control literal when the tokenizer knows it, else text; ends with the end-of-sentence token.</summary>
    private static int[] Reply(params string[] pieces)
    {
        DeepSeekTokenizer tok = new();
        List<int> ids = [];
        foreach (string piece in pieces) ids.AddRange(tok.Encode(piece, addSpecial: true));
        ids.Add(tok.SpecialId(DeepSeekV41PromptRenderer.Eos)!.Value);
        return [.. ids];
    }

    /// <summary>One id per ASCII character and one per control literal the DeepSeek-V4.1 format uses.</summary>
    private sealed class DeepSeekTokenizer : ILlmTokenizer
    {
        private const int FirstSpecial = 100000;

        private static readonly string[] Specials =
        [
            DeepSeekV41PromptRenderer.Bos, DeepSeekV41PromptRenderer.Eos, DeepSeekV41PromptRenderer.UserToken, DeepSeekV41PromptRenderer.AssistantToken,
            DeepSeekV41PromptRenderer.SystemToken, DeepSeekV41PromptRenderer.LatestReminderToken, DeepSeekV41Tools.ThinkStart, DeepSeekV41Tools.ThinkEnd,
            DeepSeekV41Tools.DsmlToken, DeepSeekV41PromptRenderer.ImagePlaceholder,
        ];

        public IReadOnlyList<string> SpecialLiterals { get; } = [.. Specials.OrderByDescending(s => s.Length)];

        public int? BosId => SpecialId(DeepSeekV41PromptRenderer.Bos);

        public int? EosId => SpecialId(DeepSeekV41PromptRenderer.Eos);

        public IReadOnlyList<int> StopIds => [EosId!.Value];

        public string? BosToken => DeepSeekV41PromptRenderer.Bos;

        public string? EosToken => DeepSeekV41PromptRenderer.Eos;

        public int? SpecialId(string token) => Array.IndexOf(Specials, token) is int i and >= 0 ? FirstSpecial + i : null;

        public int[] EncodeOrdinary(string text) => [.. text.Select(c => c < 128 ? (int)c : throw new NotSupportedException("ASCII only."))];

        public int[] Encode(string text, bool addSpecial)
        {
            List<int> ids = [];
            for (int i = 0; i < text.Length;)
            {
                string? literal = addSpecial ? SpecialLiterals.FirstOrDefault(l => string.CompareOrdinal(text, i, l, 0, l.Length) == 0) : null;
                if (literal is not null)
                {
                    ids.Add(SpecialId(literal)!.Value);
                    i += literal.Length;
                    continue;
                }
                ids.AddRange(EncodeOrdinary(text[i].ToString()));
                i++;
            }
            return [.. ids];
        }

        public string Decode(IReadOnlyList<int> ids) => string.Concat(ids.Where(id => id < FirstSpecial).Select(id => (char)id));

        public byte[]? TokenBytes(int id, bool includeSpecial) =>
            id < FirstSpecial ? [(byte)id] : includeSpecial ? Encoding.UTF8.GetBytes(Specials[id - FirstSpecial]) : [];
    }
}
