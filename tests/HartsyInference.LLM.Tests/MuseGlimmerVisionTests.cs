using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests;

public sealed class MuseGlimmerVisionTests
{
    [Theory]
    [InlineData(56, 28, 56, 28)]
    [InlineData(4032, 2016, 1260, 616)]
    [InlineData(16, 16, 28, 28)]
    public void ResizeKeepsTheBestLegalAspect(int width, int height, int expectedWidth, int expectedHeight)
    {
        Assert.Equal((expectedWidth, expectedHeight), MuseGlimmerVisionEncoder.ResizeTarget(width, height, 28, 1024));
    }

    [Fact]
    public void TemplateSplicesOnlyTheAttachedImage()
    {
        string[] tokens = ["<|bos|>", "<|patch|>", "<|image_start|>", "<|image_end|>", "X", "XX"];
        GgufTokenizer tokenizer = new(tokens, ["X X"], [3, 3, 3, 3, 1, 1], bosId: 0, eosId: null);
        JinjaChatTemplate template = new("""
            {%- for message in messages -%}
                {%- for part in message.content -%}
                    {%- if part.type == 'image' -%}
                        {{- '<|patch|>' -}}
                    {%- else -%}
                        {{- part.text -}}
                    {%- endif -%}
                {%- endfor -%}
            {%- endfor -%}
            """);
        (int[] pre, int[] post) = MultimodalGenerator.BuildMusePrompt(template, tokenizer, "X<|patch|>");
        Assert.Equal(new[] { 0, 2 }, pre);
        Assert.Equal(3, post[0]);
        Assert.Contains(4, post);
        Assert.DoesNotContain(1, post);
    }
}
