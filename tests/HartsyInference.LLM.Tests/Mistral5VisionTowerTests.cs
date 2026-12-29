using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests;

public sealed class Mistral5VisionTowerTests
{
    private const string Configuration = """
        {"hidden_size":4,"num_attention_heads":1,"intermediate_size":8,"num_hidden_layers":1,
         "patch_size":1,"spatial_merge_size":2,"image_size":4,"rope_theta":10000,"num_channels":3,
         "adapter_bias":false,"add_pre_mm_projector_layer_norm":true,"mm_projector_id":"patch_merge",
         "projector_gelu_tanh_approximate":true}
        """;

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void NativeTowerUsesChannelMajorPatchMergingAndTheConfiguredAdapter()
    {
        using JsonDocument config = JsonDocument.Parse(Configuration);
        using CpuBackend cpu = new();
        using Tensor pixels = new(new TensorShape(1, 3, 2, 2), DType.F32);
        Span<float> values = pixels.AsSpan<float>();
        values[1] = 1;
        values[6] = 1;
        values[11] = 1;
        Mistral5VisionTower tower = new(config.RootElement, 4, FixtureWeight);
        using Tensor result = tower.Encode(cpu, pixels);

        const float epsilon = 1e-5f;
        float encoded = 1 / MathF.Sqrt(0.25f + epsilon);
        float projected = encoded / MathF.Sqrt(encoded * encoded * 0.25f + epsilon);
        float expected = 0.5f * projected * (1 + MathF.Tanh(MathF.Sqrt(2 / MathF.PI)
            * (projected + 0.044715f * projected * projected * projected)));
        Assert.Equal(new TensorShape(1, 1, 4), result.Shape);
        Assert.All(result.AsSpan<float>()[..3].ToArray(), element => Assert.InRange(element, expected - 1e-5f, expected + 1e-5f));
        Assert.Equal(0f, result.AsSpan<float>()[3]);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void NonalignedRgbUsesThePinnedImageGridAndOpenCvF32Normalization()
    {
        using JsonDocument config = JsonDocument.Parse(Configuration);
        Mistral5VisionTower tower = new(config.RootElement, 4, FixtureWeight);
        byte[] rgb = Enumerable.Range(0, 18).Select(i => (byte)(13 * i)).ToArray();
        using Tensor pixels = tower.PreprocessRgb(rgb, 3, 2);
        Assert.Equal((1, 2), tower.ImageGrid(3, 2));
        Assert.Equal((1, 2), tower.ImageGrid(7, 4));
        Assert.Equal(new TensorShape(1, 3, 2, 4), pixels.Shape);
        float[] expected = [-1.79226255f, -1.41270339f, -1.03314435f, -0.65358526f,
            -0.08424664f, 0.29531252f, 0.67487156f, 1.05443060f,
            -1.55699611f, -1.16679418f, -0.77659214f, -0.38639018f,
            0.19891284f, 0.58911479f, 0.97931671f, 1.36951864f,
            -1.11049807f, -0.74077636f, -0.37105459f, -0.00133289f,
            0.55324978f, 0.92297149f, 1.29269314f, 1.66241491f];
        Span<float> actual = pixels.AsSpan<float>();
        for (int i = 0; i < actual.Length; i++)
            Assert.InRange(actual[i], expected[i] - 1e-6f, expected[i] + 1e-6f);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void OnlyPatchPlaceholdersReceiveImageFeaturesAcrossDecoderChunks()
    {
        string[] vocabulary = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "<a>", "<b>", "<c>", "<d>", "[IMG]", "<f>", "[IMG_BREAK]", "[IMG_END]", "X", "XX"];
        GgufTokenizer tokenizer = new(vocabulary, ["X X"], [.. Enumerable.Repeat(3, 14), 1, 1], bosId: 0, eosId: 1);
        Mistral5ChatTemplate template = new();
        ChatMessage[] messages = [ChatMessage.User("X")];
        (int[] tokens, int[] positions) = template.EncodeImage(tokenizer, messages, null, null, 2, 2);
        Assert.Equal(new[] { 0, 2, 10, 10, 12, 10, 10, 13, 14, 3 }, tokens);
        Assert.Equal(new[] { 2, 3, 5, 6 }, positions);
        Assert.Equal(new[] { 0, 2, 14, 3 }, template.Encode(tokenizer, messages, true));

        using Tensor features = new(new TensorShape(1, 4, 2), DType.F32);
        float[] rows = [1, 2, 3, 4, 5, 6, 7, 8];
        rows.CopyTo(features.AsSpan<float>());
        Mistral5ImageRows image = new(positions, features);
        using Tensor first = new(new TensorShape(4, 2), DType.F32);
        using Tensor second = new(new TensorShape(4, 2), DType.F32);
        first.AsSpan<float>().Fill(-1);
        second.AsSpan<float>().Fill(-1);
        image.Apply(first, 0);
        image.Apply(second, 4);
        Assert.Equal(new float[] { -1, -1, -1, -1, 1, 2, 3, 4 }, first.AsSpan<float>().ToArray());
        Assert.Equal(new float[] { -1, -1, 5, 6, 7, 8, -1, -1 }, second.AsSpan<float>().ToArray());
    }

    [Theory]
    [InlineData(1, "low")]
    [InlineData(50, "low")]
    [InlineData(51, "high")]
    [InlineData(75, "high")]
    [InlineData(76, "max")]
    [InlineData(100, "max")]
    [Trait("Category", "SyntheticSmoke")]
    public void NativeReasoningEffortPrecedesTheFirstUserTurnAndShiftsImageRows(int effort, string grade)
    {
        string[] controls = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"];
        string[] ordinary = [.. "{\"reasoning_effort\":Ġ\"lowhighmax\"}X".Distinct().Select(c => c.ToString()), "XX"];
        GgufTokenizer tokenizer = new([.. controls, .. ordinary], ["X X"],
            [.. Enumerable.Repeat(3, controls.Length), .. Enumerable.Repeat(1, ordinary.Length)], bosId: 0, eosId: 1);
        Mistral5ChatTemplate template = new();
        ChatMessage[] turns = [ChatMessage.System("X"), ChatMessage.User("X"), ChatMessage.Assistant("X"), ChatMessage.User("XX")];
        int[] setting = [6, .. tokenizer.EncodeOrdinary($"{{\"reasoning_effort\": \"{grade}\"}}"), 7];
        Assert.Equal($"{{\"reasoning_effort\": \"{grade}\"}}", tokenizer.Decode(setting[1..^1]));

        (int[] unchanged, int[] originalPositions) = template.EncodeImage(tokenizer, turns, null, null, 1, 2);
        Assert.Equal(new[] { 10, 11 }, originalPositions);
        (int[] image, int[] positions) = template.EncodeImage(tokenizer, turns, true, effort, 1, 2);
        Assert.Equal((int[])[.. unchanged[..4], .. setting, .. unchanged[4..]], image);
        Assert.Equal(originalPositions.Select(position => position + setting.Length), positions);

        int[] text = template.Encode(tokenizer, turns, true);
        Assert.Equal((int[])[.. text[..4], .. setting, .. text[4..]],
            template.Encode(tokenizer, turns, true, true, null, effort));
        Assert.Throws<ArgumentOutOfRangeException>(() => template.Encode(tokenizer, turns, true, null, null, 0));
        Assert.Throws<NotSupportedException>(() => template.Encode(tokenizer, turns, true, false, null, effort));
    }

    private static Tensor FixtureWeight(string name)
    {
        if (name.EndsWith("norm.weight", StringComparison.Ordinal) || name == "vision_encoder.ln_pre.weight")
        {
            Tensor norm = new(new TensorShape(4), DType.F32);
            norm.AsSpan<float>().Fill(1);
            return norm;
        }
        if (name == "vision_encoder.patch_conv.weight")
        {
            Tensor patch = new(new TensorShape(4, 3, 1, 1), DType.F32);
            for (int c = 0; c < 3; c++) patch.AsSpan<float>()[4 * c] = 1;
            return patch;
        }
        if (name == "patch_merger.merging_layer.weight")
        {
            Tensor merger = new(new TensorShape(4, 16), DType.F32);
            for (int c = 0; c < 3; c++) merger.AsSpan<float>()[16 * c + 5 * c + 1] = 1;
            return merger;
        }
        if (name.EndsWith("feed_forward.w2.weight", StringComparison.Ordinal))
            return new Tensor(new TensorShape(4, 8), DType.F32);
        if (name.Contains(".feed_forward.", StringComparison.Ordinal))
            return new Tensor(new TensorShape(8, 4), DType.F32);
        Tensor weight = new(new TensorShape(4, 4), DType.F32);
        if (name.StartsWith("vision_language_adapter.", StringComparison.Ordinal))
            for (int i = 0; i < 4; i++) weight.AsSpan<float>()[5 * i] = 1;
        return weight;
    }
}
