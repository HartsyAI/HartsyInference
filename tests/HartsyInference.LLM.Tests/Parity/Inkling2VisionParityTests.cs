using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A one-block Inkling 2 ViT compared to transformers 5.27.1. See tests/python-reference/dump_inkling2_vision.py.</summary>
public sealed class Inkling2VisionParityTests
{
    private static readonly byte[] Pixels = [.. Enumerable.Range(0, 45).Select(i => (byte)(i * 5))];
    private static readonly float[] Expected = [0.007325977f, -0.027462214f, 0.20068714f, -0.6652652f,
        0.009589747f, 0.11589356f, 0.231727f, -0.7182121f];

    [Fact]
    public void NativeBf16HwcPatchWeightsMatchTransformers()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            File.WriteAllText(Path.Combine(dir.FullName, "config.json"), """
                {"vision_config":{"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"native_patch_size":2,
                "posemb_grid_size":2,"projection_hidden_dim":8,"text_hidden_size":4,"mlp_ratio":1.5,
                "adapter_merge_size":2,"layer_norm_eps":0.00001}}
                """);
            using SafeTensorsLoader weights = new();
            weights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", "vision.safetensors"));
            using Inkling2VisionEncoder vision = Inkling2VisionEncoder.FromHf(dir.FullName, weights.GetAllTensors());
            using CpuBackend cpu = new();
            using Tensor input = vision.PreprocessImage(Pixels, 5, 3);
            using Tensor projected = vision.Encode(cpu, input);
            Assert.Equal(new TensorShape(1, 2, 4), projected.Shape);
            for (int i = 0; i < Expected.Length; i++)
                Assert.InRange(Math.Abs(Expected[i] - projected.AsSpan<float>()[i]), 0f, 2e-5f);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("F32")]
    [InlineData("F16")]
    [InlineData("BF16")]
    [InlineData("Q8_0")]
    public void NonSquarePartialPatchesMatchReference(string format)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            Inkling2VisionFixture.Write(path, format);
            using Inkling2VisionEncoder vision = Inkling2VisionEncoder.Load(path);
            using CpuBackend cpu = new();
            using Tensor pixels = vision.PreprocessImage(Pixels, 5, 3);
            Assert.Equal(new TensorShape(1, 3, 4, 8), pixels.Shape);
            Assert.Equal(-128.5f / 127.5f, pixels.AsSpan<float>()[5]);
            Assert.Equal(2, vision.TokenCount(5, 3));
            using Tensor actual = vision.Encode(cpu, pixels);
            Assert.Equal(new TensorShape(1, 2, 4), actual.Shape);
            Assert.Equal(2, vision.TokensPerImage);
            // HWC merge order, half-pixel interpolation, two scaled residuals and the CLS-mediated attention path.
            float tolerance = format == "Q8_0" ? 0.02f : 2e-5f;
            for (int i = 0; i < Expected.Length; i++)
                Assert.InRange(Math.Abs(Expected[i] - actual.AsSpan<float>()[i]), 0f, tolerance);
            using Tensor transparent = vision.PreprocessImage(new byte[9 * 3], 9, 1, new byte[9]);
            Assert.Equal((204f - 127.5f) / 127.5f, transparent.AsSpan<float>()[0]);
            Assert.Equal((153f - 127.5f) / 127.5f, transparent.AsSpan<float>()[8]);
            Assert.Throws<OperationCanceledException>(() => vision.Encode(cpu, pixels, new CancellationToken(true)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [RealWeightsFact("HARTSY_INKLING2_MMPROJ")]
    [Trait("Category", "Integration")]
    public void PublishedTowerProjectsAnRgbImage()
    {
        using Inkling2VisionEncoder vision = Inkling2VisionEncoder.Load(Environment.GetEnvironmentVariable("HARTSY_INKLING2_MMPROJ")!);
        using CpuBackend cpu = new();
        byte[] rgb = [.. Enumerable.Range(0, 3 * 63 * 32).Select(i => (byte)(i * 29))];
        using Tensor pixels = vision.PreprocessImage(rgb, 63, 32);
        using Tensor projected = vision.Encode(cpu, pixels);
        Assert.Equal(new TensorShape(1, 2, 2304), projected.Shape);
        float[] rows = projected.AsSpan<float>().ToArray();
        Assert.All(rows, value => Assert.True(float.IsFinite(value)));
        Assert.False(rows.AsSpan(0, 2304).SequenceEqual(rows.AsSpan(2304)));
    }
}
