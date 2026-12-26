using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class DustSourceServiceTests
{
    [Theory]
    [InlineData(897, 577, 608, 384)]
    [InlineData(512, 512, 512, 512)]
    [InlineData(384, 256, 384, 256)]
    [InlineData(512, 513, 512, 512)]
    [InlineData(1, 1, 32, 32)]
    [InlineData(80, 112, 64, 128)]
    public void FitsDrawingsToThePatchGrid(int w, int h, int expectedWidth, int expectedHeight) =>
        Assert.Equal((expectedWidth, expectedHeight), Qwen35VisionTower.FitReference(w, h, 512 * 512));

    [Fact]
    public void FlattensStraightAlphaOntoWhiteWithoutChangingTheInput()
    {
        ImageData input = new() { Rgb = new byte[32 * 32 * 3], Width = 32, Height = 32, Alpha = new byte[32 * 32] };
        input.Alpha[1] = 128;
        input.Alpha[2] = 255;
        ImageData sized = DustSourceService.Prepare(input);
        Assert.Null(sized.Alpha);
        Assert.Equal(new byte[] { 255, 255, 255, 127, 127, 127, 0, 0, 0 }, sized.Rgb[..9]);
        Assert.All(input.Rgb, b => Assert.Equal(0, b));
    }

    [Fact]
    public void AcceptsExactlyOneModalityAndRejectsInvalidStorageAndBudgets()
    {
        ImageData input = new() { Rgb = [12, 34, 56], Width = 1, Height = 1 };
        DustSourceService.Validate("plate", null, 1);
        DustSourceService.Validate(null, [input, input, input, input], 15000);
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate(" ", [], 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate("plate", [input], 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate("<|image_pad|>", null, 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate(null, [input, input, input, input, input], 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate(null, [input with { Alpha = [] }], 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate(null, [input with { Rgb = [] }], 1));
        Assert.Throws<ArgumentException>(() => DustSourceService.Validate(null, [input with { Width = int.MaxValue }], 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => DustSourceService.Validate("plate", null, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => DustSourceService.Validate("plate", null, 15001));
    }

    [SnapshotFact]
    [Trait("Category", "Integration")]
    public void SnapshotTemplatePreservesTheHeaderAndSeparatesImageBlocks()
    {
        string dir = Environment.GetEnvironmentVariable("HARTSY_DUST_DIR")!;
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(dir);
        (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(dir, HfStopIds.Read(dir, null), bos, eos, hfWhitespace: true);
        for (int count = 0; count <= 4; count++)
        {
            int[] counts = Enumerable.Range(1, count).ToArray();
            string? description = count == 0 ? "Plate 80 × 40 × 6 mm" : null;
            string message = description ?? string.Join("\n", counts.Select(n =>
                "<|vision_start|>" + string.Concat(Enumerable.Repeat("<|image_pad|>", n)) + "<|vision_end|>"));
            string expected = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n<|im_start|>user\n"
                + "{\"task\":\"generate\",\"lang\":\"sand3d\",\"version\":\"1.x.x\",\"form\":\"parts\",\"joints\":false}\n\n"
                + message + "<|im_end|>\n<|im_start|>assistant\n";
            Assert.Equal(tokenizer.Encode(expected, addSpecial: true), DustSourceService.PromptIds(tokenizer, template, description, counts));
        }
    }

    private sealed class SnapshotFactAttribute : FactAttribute
    {
        public SnapshotFactAttribute()
        {
            if (!Directory.Exists(Environment.GetEnvironmentVariable("HARTSY_DUST_DIR")))
                Skip = "Set HARTSY_DUST_DIR to the original Dust 2B snapshot.";
        }
    }
}
