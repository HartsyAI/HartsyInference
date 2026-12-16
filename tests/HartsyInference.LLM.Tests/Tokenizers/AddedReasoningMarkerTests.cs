using System.Text.Json.Nodes;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.Tokenizers;

/// <summary>Nanbeige's <c>tokenizer.json</c> lists <c>&lt;think&gt;</c> and <c>&lt;/think&gt;</c> as added tokens that are not special, so the reasoning parser must find them among all added tokens:
/// with <see cref="ILlmTokenizer.SpecialId"/> alone the answer came back with its reasoning inside.</summary>
public sealed class AddedReasoningMarkerTests
{
    private const int Open = 262, Close = 263;

    private static SentencePieceBpeTokenizer Load()
    {
        JsonObject vocab = new() { ["<unk>"] = 0 };
        for (int b = 0; b < 256; b++) vocab[$"<0x{b:X2}>"] = b + 1;
        vocab["▁"] = 257; vocab["a"] = 258; vocab["▁a"] = 259;
        vocab["<think>"] = Open; vocab["</think>"] = Close;
        JsonObject root = new()
        {
            ["added_tokens"] = new JsonArray(
                new JsonObject { ["id"] = Open, ["content"] = "<think>", ["special"] = false, ["normalized"] = false },
                new JsonObject { ["id"] = Close, ["content"] = "</think>", ["special"] = false, ["normalized"] = false }),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new JsonObject { ["type"] = "Metaspace", ["replacement"] = "▁", ["prepend_scheme"] = "first", ["split"] = false },
            ["model"] = new JsonObject { ["type"] = "BPE", ["unk_token"] = "<unk>", ["byte_fallback"] = true, ["vocab"] = vocab, ["merges"] = new JsonArray("▁ a") },
        };
        return SentencePieceBpeTokenizer.FromTokenizerJson(System.Text.Encoding.UTF8.GetBytes(root.ToJsonString()), new SentencePieceBpeOptions());
    }

    [Fact]
    public void ANonSpecialAddedToken_HasNoSpecialId_ButIsFoundAsAnAddedToken()
    {
        SentencePieceBpeTokenizer tokenizer = Load();

        Assert.Null(tokenizer.SpecialId("<think>"));
        Assert.Equal(Open, ((ILlmTokenizer)tokenizer).AddedTokenId("<think>"));
        Assert.Equal(Close, ((ILlmTokenizer)tokenizer).AddedTokenId("</think>"));
    }

    [Fact]
    public void AGenerationPromptThatOpensThinking_OpensReasoning_WithNonSpecialMarkers()
    {
        JinjaChatTemplate template = new("{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}<think>\n{% endif %}");

        ParserInitialState state = template.ResolveParserState(Load(), [ChatMessage.User("a")], enableThinking: null, tools: null);

        Assert.True(state.ReasoningOpen);
    }
}
