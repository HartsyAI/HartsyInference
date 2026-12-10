using HartsyInference.Engine.Features.DuoIntent;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The stream at the context limit, as upstream's <c>next_intent_states</c> (inclusionAI/Duo @068e357) handles it: a rendered turn of
/// <c>max_intent_tokens</c> or more ends the reply with <c>context_limit</c> before any forward; decoding stops at the room left, and such a
/// stop is reported neither ended nor truncated, because upstream sets <c>truncated</c> only when <c>max_new_tokens</c> tokens were decoded.</summary>
public sealed class DuoIntentStreamLimitTests
{
    private static readonly Dictionary<string, int> Specials = new()
    {
        ["<|endoftext|>"] = 151643, ["<|im_start|>"] = 151644, ["<|im_end|>"] = 151645, ["<|vision_start|>"] = 151652, ["<|vision_end|>"] = 151653,
        ["<|video_pad|>"] = 151656, ["<wait>"] = 151676, ["<blank>"] = 151677, ["<chunk_708>"] = 151679, ["<speak>"] = 151680,
    };

    private static readonly DuoIntentTokens Tokens = new(new DuoIntentTestTokenizer(Specials, new Dictionary<string, int>()));

    [Fact]
    public void ATurnAtTheLimitEndsTheReplyBeforeAnyForward()
    {
        int prompt = PromptLength(released: false);
        DuoScriptedForward model = new();
        DuoIntentStream stream = Open(model, maxIntentTokens: prompt);
        int calls = model.Calls.Count;
        Assert.Null(stream.Next(out string? reason));
        Assert.Equal("context_limit", reason);
        Assert.Equal(calls, model.Calls.Count);
    }

    [Fact]
    public void DecodingStopsAtTheRoomLeft_NotTruncatedNotEnded()
    {
        int prompt = PromptLength(released: true);
        DuoScriptedForward model = new();
        // Room for the prompt and four decoded tokens; the chunk limit (8) is not reached.
        DuoIntentStream stream = Open(model, maxIntentTokens: prompt + 4, maxNewTokens: 8, released: true);
        model.Script = [Specials["<speak>"], 'a', 'b', 'c', 'd', 'e', 'f'];
        model.Step = 0;
        DuoIntentChunk chunk = stream.Next(out _)!;
        Assert.Equal(4, chunk.RawTokenIds.Length);
        Assert.True(chunk.Speak);
        Assert.False(chunk.Ended);
        Assert.False(chunk.Truncated);
        Assert.Null(stream.Next(out string? reason));
        Assert.Equal("context_limit", reason);
    }

    [Fact]
    public void DecodingMaxNewTokensIsTruncated()
    {
        DuoScriptedForward model = new();
        DuoIntentStream stream = Open(model, maxIntentTokens: 262_144, maxNewTokens: 3, released: true);
        model.Script = [Specials["<speak>"], 'a', 'b', 'c', 'd', 'e', 'f'];
        model.Step = 0;
        DuoIntentChunk chunk = stream.Next(out _)!;
        Assert.Equal(3, chunk.RawTokenIds.Length);
        Assert.True(chunk.Truncated);
    }

    /// <summary>The length of the next chunk's rendered conversation, from the same stream with room to spare.</summary>
    private static int PromptLength(bool released)
    {
        DuoScriptedForward model = new();
        DuoIntentStream stream = Open(model, maxIntentTokens: 262_144, released: released);
        model.Script = [Specials["<|im_end|>"]];
        stream.Next(out _);
        return stream.History.Last(s => s.Role == "user_prompt").Stop;
    }

    /// <summary>A stream with a one-chunk request; <paramref name="released"/> puts the speech in an earlier request position so the gate
    /// lets chunk 0 decode.</summary>
    private static DuoIntentStream Open(DuoScriptedForward model, int maxIntentTokens, int maxNewTokens = 128, bool released = false)
    {
        DuoIntentStream stream = new(model, Tokens, "<chunk_708>", "A test assistant.",
            new DuoIntentStreamOptions(MaxNewTokens: maxNewTokens, MaxIntentTokens: maxIntentTokens));
        DuoUserToken[] user = DuoUserSpeech.AlignedTokens(Tokens, "hi", [new DuoAlignedItem("hi", 10, 200)], 0);
        int[][] bodies = DuoUserSpeech.TokenChunks(user, 2);
        stream.Begin(new DuoIntentRequest(user, bodies, DuoUserSpeech.BodyTexts(Tokens, bodies),
            [new DuoIntentVisual(9, 2, 2, 2), new DuoIntentVisual(9, 2, 2, 2)]), 0);
        if (released)
        {
            // Chunk 0 is under the gate (the utterance ends in it); spend it so the next chunk decodes.
            model.Script = [Specials["<wait>"]];
            stream.Next(out _);
        }
        return stream;
    }
}
