using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Gguf;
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
    public void CpuImageWorkspacePricesTheFullPatchGridAndWindowMask()
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            using (Tensor matrix = new(new TensorShape(16, 4), DType.F16))
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("clip.vision.projector_type", "muse-glimmer-1.5");
                writer.SetMetadata("clip.vision.embedding_length", 16u);
                writer.SetMetadata("clip.vision.attention.head_count", 2u);
                writer.SetMetadata("clip.vision.feed_forward_length", 32u);
                writer.SetMetadata("clip.vision.block_count", 2u);
                writer.SetMetadata("clip.vision.patch_size", 14u);
                writer.SetMetadata("clip.vision.spatial_merge_size", 2u);
                writer.SetMetadata("clip.vision.projection_dim", 32u);
                writer.SetMetadata("clip.vision.image_size", 56u);
                writer.SetMetadata("clip.vision.image_mean", new[] { 0.5f, 0.5f, 0.5f });
                writer.SetMetadata("clip.vision.image_std", new[] { 0.5f, 0.5f, 0.5f });
                writer.SetMetadata("clip.vision.attention.layer_norm_epsilon", 1e-5f);
                writer.AddTensor("v.position_embd.weight", matrix);
                writer.AddTensor("v.blk.0.attn_q.weight", matrix);
                writer.AddTensor("mm.0.weight", matrix);
                writer.AddTensor("mm.1.weight", matrix);
                writer.Flush();
            }

            using MuseGlimmerVisionEncoder encoder = MuseGlimmerVisionEncoder.Load(path);
            (int tokens, long small) = encoder.CpuImageWorkspace(56, 28);
            (int wideTokens, long wide) = encoder.CpuImageWorkspace(476, 28);
            Assert.Equal(2, tokens);
            Assert.Equal(17, wideTokens);
            Assert.True(wide > small + 68 * 68 * sizeof(float));
            Assert.Equal(2, encoder.CpuImageWorkspace(56, 28).Tokens);
        }
        finally
        {
            File.Delete(path);
        }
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

    [Fact]
    public void DirectAnswerContinuesTheTemplatesUserChannelAndParsesItsBody()
    {
        string[] controls = ["<|bos|>", "<|patch|>", "<|image_start|>", "<|image_end|>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"];
        string[] text = [.. "assistant to=userXĠ".Distinct().Select(c => c.ToString()), "XX"];
        GgufTokenizer tokenizer = new([.. controls, .. text], ["X X"],
            [.. Enumerable.Repeat(3, controls.Length), .. Enumerable.Repeat(1, text.Length)], bosId: 0, eosId: null);
        JinjaChatTemplate template = new("""
            {%- for message in messages -%}
                {%- if message.role == 'assistant' -%}
                    {{- '<|start|>assistant to=user<|message|>' ~ message.content ~ '<|eot|>' -}}
                {%- else -%}
                    {{- '<|patch|>X<|eot|>' -}}
                {%- endif -%}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
                {{- '<|start|>assistant' -}}
            {%- endif -%}
            """);

        (int[] pre, int[] post) = MultimodalGenerator.BuildMusePrompt(template, tokenizer, "X", directAnswer: true);
        (int[] defaultPre, int[] defaultPost) = MultimodalGenerator.BuildMusePrompt(template, tokenizer, "X");
        Assert.Equal(defaultPre, pre);
        Assert.Equal(3, post[0]);
        Assert.Equal(5, post[^1]);
        Assert.NotEqual(post[^1], defaultPost[^1]);

        MuseSparkOutputParser parser = new(tokenizer, tools: null, startsInContent: true);
        parser.Push(Assert.Single(tokenizer.Encode("X", addSpecial: false)), static _ => { });
        parser.Finish(static _ => { });
        Assert.Equal("X", parser.Result.Content);
        Assert.Empty(parser.Result.Reasoning);
        Assert.False(parser.Result.Malformed);
    }
}
