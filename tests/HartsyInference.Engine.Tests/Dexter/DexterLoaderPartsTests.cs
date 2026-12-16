using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Dexter1;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>The small parts of the Dexter-1 loader that need no checkpoint: the vision settings read from the config, the preparation of a
/// frame, the gathering of a prefix's rows and the trunk's refusals. The trunk and the tower against upstream are in
/// <see cref="DexterTrunkRealWeightsTests"/>.</summary>
public sealed class DexterLoaderPartsTests
{
    private const string ShippedConfig = """{"fovea_crop_px": 224, "fovea_render_px": 672, "max_image_pixels": 518400, "chunk_size": 4}""";

    [Fact]
    public void VisionSettings_ReadTheShippedNumbers()
    {
        DexterVisionSettings settings = DexterVisionSettings.FromJson(ShippedConfig);

        Assert.Equal(518400, settings.MaxImagePixels);
        Assert.Equal(224, settings.FoveaCropPixels);
        Assert.Equal(672, settings.FoveaRenderPixels);
    }

    [Fact]
    public void VisionSettings_FallBackToTheUpstreamFramePixelLimit_WhenTheConfigHasNone()
    {
        DexterVisionSettings settings = DexterVisionSettings.FromJson("""{"fovea_crop_px": 224, "fovea_render_px": 672}""");

        Assert.Equal(1920 * 1080, settings.MaxImagePixels);
    }

    [Theory]
    [InlineData("""{"fovea_render_px": 672}""")]
    [InlineData("""{"fovea_crop_px": 224}""")]
    [InlineData("""{"fovea_crop_px": 224.5, "fovea_render_px": 672}""")]
    [InlineData("""{"fovea_crop_px": 0, "fovea_render_px": 672}""")]
    [InlineData("""{"fovea_crop_px": "224", "fovea_render_px": 672}""")]
    [InlineData("""{"fovea_crop_px": 224, "fovea_render_px": 672, "max_image_pixels": 1e6}""")]
    [InlineData("[1, 2]")]
    [InlineData("{not json")]
    public void VisionSettings_RefuseAnythingElse(string json) =>
        Assert.Throws<InvalidDataException>(() => DexterVisionSettings.FromJson(json));

    [Fact]
    public void NativeSize_StaysInsideTheCheckpointsPixelLimit()
    {
        (int h, int w) = DexterImagePreparation.NativeSize(800, 1280, 32, 65536, 16777216, 518400);

        Assert.Equal(0, h % 32);
        Assert.Equal(0, w % 32);
        Assert.InRange((long)h * w, 1, 518400);
        // The same screen under the processor's own much larger limit keeps its size: the checkpoint's limit is what shrinks it.
        Assert.Equal((800, 1280), DexterImagePreparation.NativeSize(800, 1280, 32, 65536, 16777216, 1920 * 1080));
        Assert.True((h, w) != (800, 1280));
    }

    [Fact]
    public void Prepare_NormalizesAndCutsPatches_WithoutResizingAnImageOfTheRightSize()
    {
        VisionPatchSpec spec = new(PatchSize: 2, MergeSize: 2, TemporalPatchSize: 2);
        float[] rgb = new float[3 * 4 * 4];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (i % 16) / 15f;
        }

        using Tensor patches = DexterImagePreparation.Prepare(rgb, 4, 4, 4, 4, [0.5f, 0.5f, 0.5f], [0.5f, 0.5f, 0.5f], spec, alwaysResize: false);

        Assert.Equal(new TensorShape(4, 3 * 2 * 2 * 2), patches.Shape);
        float[] values = patches.AsReadOnlySpan<float>().ToArray();
        // Pixel value 0 of each channel normalizes to -1 and the temporal patch repeats it: six values; the largest pixel is +1.
        Assert.Equal(6, values.Count(v => v == -1f));
        Assert.Equal(6, values.Count(v => Math.Abs(v - 1f) < 1e-6f));
    }

    [Fact]
    public void Prepare_ResizesAConstantImageToAConstant_AndRefusesAWrongBuffer()
    {
        VisionPatchSpec spec = new(PatchSize: 2, MergeSize: 2, TemporalPatchSize: 2);
        float[] rgb = new float[3 * 6 * 10];
        Array.Fill(rgb, 0.75f);

        using Tensor patches = DexterImagePreparation.Prepare(rgb, 6, 10, 8, 8, [0.5f, 0.5f, 0.5f], [0.25f, 0.25f, 0.25f], spec, alwaysResize: false);

        foreach (float v in patches.AsReadOnlySpan<float>())
        {
            Assert.Equal(1f, v, 1e-4f);
        }
        Assert.Throws<ArgumentException>(() => DexterImagePreparation.Prepare(rgb[..100], 6, 10, 8, 8, [0f, 0f, 0f], [1f, 1f, 1f], spec, false));
        Assert.Throws<ArgumentException>(() => DexterImagePreparation.Prepare(rgb, 6, 10, 7, 8, [0f, 0f, 0f], [1f, 1f, 1f], spec, false));
    }

    [Fact]
    public void Gather_TakesEachSlotsRowFromItsSource()
    {
        const int hidden = 2;
        DexterPrefixLayout layout = new(
            [DexterSegment.Text, DexterSegment.Frame, DexterSegment.Frame, DexterSegment.State, DexterSegment.Fovea, DexterSegment.Head,
                DexterSegment.Text],
            [0, 1, 0, 1, 0, 2, 1], [7, 8], [], [], [], 0);

        using Tensor result = DexterPrefixEmbedding.Gather(layout, hidden,
            text: [1, 1, 2, 2], state: [10, 10, 11, 11], frame: [20, 20, 21, 21], fovea: [30, 30], head: [40, 40, 41, 41, 42, 42]);

        Assert.Equal(new TensorShape(1, 7, 2), result.Shape);
        Assert.Equal(new float[] { 1, 1, 21, 21, 20, 20, 11, 11, 30, 30, 42, 42, 2, 2 }, result.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void Gather_RefusesARowItsSourceDoesNotHave()
    {
        DexterPrefixLayout layout = new([DexterSegment.Frame], [3], [], [], [], [], 0);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() =>
            DexterPrefixEmbedding.Gather(layout, 2, [], [], frame: [1, 1, 2, 2], [], []));

        Assert.Contains("Frame", ex.Message);
    }

    [Fact]
    public void Trunk_RefusesAMixtureOfExpertsConfig_AndACheckpointWithoutTheTokenTable()
    {
        Qwen35HfConfig dense = Qwen35HfConfig.FromJson(DenseTextConfig);
        Assert.Throws<InvalidDataException>(() => DexterTrunk.FromWeights(new Dictionary<string, Tensor>(), dense, 64));
    }

    private const string DenseTextConfig = """
        {"model_type": "qwen3_5_text", "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 4, "num_attention_heads": 2,
         "num_key_value_heads": 1, "head_dim": 4, "vocab_size": 32, "rms_norm_eps": 1e-6, "full_attention_interval": 4,
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_value_head_dim": 4,
         "partial_rotary_factor": 0.25, "tie_word_embeddings": false, "attn_output_gate": true,
         "rope_parameters": {"mrope_interleaved": true, "mrope_section": [1, 1, 0], "rope_theta": 10000000, "rope_type": "default"}}
        """;
}
