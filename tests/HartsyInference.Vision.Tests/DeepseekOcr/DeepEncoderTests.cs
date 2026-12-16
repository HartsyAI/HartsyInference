using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DeepseekOcr;
using HartsyInference.Vision.Vit;

namespace HartsyInference.Vision.Tests.DeepseekOcr;

/// <summary>The DeepSeek-OCR tower's layout against the upstream assembly code (random tiny weights, <c>tools/parity/dump_deepencoder_fixture.py</c>)
/// and the image padding against PIL <c>ImageOps.pad</c>.</summary>
public sealed class DeepEncoderTests
{
    [Fact]
    public void Encode_LaysOutProjectedRowsRowEndTokensAndTheSeparatorLikeUpstream()
    {
        using SafeTensorsLoader f = new();
        f.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "vit_deepencoder_tiny.safetensors"));
        Dictionary<string, Tensor> weights = [];
        foreach (KeyValuePair<string, Tensor> kv in f.GetAllTensors())
        {
            if (kv.Key.StartsWith("sam.", StringComparison.Ordinal)) weights["model.sam_model." + kv.Key[4..]] = kv.Value;
            else if (kv.Key.StartsWith("clip.", StringComparison.Ordinal)) weights["model.vision_model." + kv.Key[5..]] = kv.Value;
            else if (kv.Key.StartsWith("asm.", StringComparison.Ordinal)) weights["model." + kv.Key[4..]] = kv.Value;
        }

        using IBackend backend = new CpuBackend();
        SamVitConfig sam = new(16, 32, 4, 2, 4, 3, [1, 3], 16, [24, 32]);
        VitPatchInputConfig clip = new(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu);
        using DeepEncoder encoder = new(weights, sam, clip);

        Assert.Equal(24, encoder.OutputDim);
        Assert.Equal(7, encoder.PlaceholderCount(128));   // a 2x2 grid: two rows of two tokens and a row-end each, then the separator
        using Tensor output = encoder.Encode(backend, f.GetTensor("sam_input"));

        Tensor expected = f.GetTensor("asm_output");
        Assert.Equal(expected.Shape, output.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = output.AsReadOnlySpan<float>();
        float max = 0;
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]));
            max = MathF.Max(max, MathF.Abs(e[i] - a[i]));
        }

        Assert.True(max < 2e-5f, $"max difference {max}");
    }

    [Fact]
    public void Constructor_RefusesACheckpointWithoutTheClipTower()
    {
        using SafeTensorsLoader f = new();
        f.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "vit_deepencoder_tiny.safetensors"));
        Dictionary<string, Tensor> weights = f.GetAllTensors().Where(kv => kv.Key.StartsWith("sam.", StringComparison.Ordinal))
            .ToDictionary(kv => "model.sam_model." + kv.Key[4..], kv => kv.Value);
        Assert.Throws<KeyNotFoundException>(() => new DeepEncoder(weights, new SamVitConfig(16, 32, 4, 2, 4, 3, [1, 3], 16, [24, 32]),
            new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu)));
    }

    private static byte[] Synthetic(int w, int h)
    {
        byte[] rgb = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                for (int c = 0; c < 3; c++) rgb[(y * w + x) * 3 + c] = (byte)((x * 7 + y * 13 + c * 50) % 256);
            }
        }

        return rgb;
    }

    // SHA-256 of PIL 13.0.0 ImageOps.pad(image, (64, 64), color=(127, 127, 127)) on the same synthetic picture.
    [Theory]
    [InlineData(37, 23, "1b901a270d0a9003ca7efdc2f60052e4f8c9a774c9fc0b8af375d6f2008ecf4d")]
    [InlineData(23, 37, "5e7e6821377e55d341df34be98366d61b01a7e2ad6e1358118f26d25e6e3f74d")]
    [InlineData(40, 40, "c725e04222e089337ba79433c0af987825a463bc033d42ca9d933613ce93cf9b")]
    [InlineData(64, 64, "bea791a7c58e6831895218ec1d14c11cf7c873f66b10dd3e20206afaf097831c")]
    [InlineData(200, 31, "c24097eef0569ff46ac2471740921afcfc1e0bf5e51d8d77e10f3f70fbf8bf3b")]
    [InlineData(5, 300, "a20415cdacdae9ecc91a52259e014b6d48dc67a399d2058142e50d20806af64c")]
    public void Pad_MatchesPil(int width, int height, string sha256)
    {
        byte[] padded = DeepseekOcrImagePreprocessor.Pad(Synthetic(width, height), width, height, 64);
        Assert.Equal(sha256, Convert.ToHexString(SHA256.HashData(padded)).ToLowerInvariant());
    }

    [Fact]
    public void Preprocess_NormalisesWithHalfMeanAndStd()
    {
        byte[] rgb = [0, 128, 255];
        using Tensor t = DeepseekOcrImagePreprocessor.Preprocess(rgb, 1, 1, 1);
        Assert.Equal(new TensorShape(1, 3, 1, 1), t.Shape);
        ReadOnlySpan<float> v = t.AsReadOnlySpan<float>();
        Assert.Equal(-1f, v[0]);
        Assert.Equal((128f / 255f - 0.5f) / 0.5f, v[1]);
        Assert.Equal(1f, v[2]);
    }
}
