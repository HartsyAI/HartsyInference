using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A GGUF NVFP4 weight multiplied on the device: the dequant kernel against the host codec over every scale byte and every nibble, and the
/// weight's own output scale, which rides in the GEMM alpha and so is never rounded into a 16-bit weight value.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Nvfp4GgufCudaTests(ITestOutputHelper output)
{
    private const int Rows = 512, Columns = Codec_NVFP4.BlockElems;

    private static Tensor CoveringWeight()
    {
        Tensor packed = new(new TensorShape(Rows, Columns), DType.NVFP4);
        Span<byte> raw = packed.AsSpan<byte>();
        int block = 0;
        for (int scale = 0; scale < 256; scale++)
        {
            foreach (int variant in new[] { 0, 8 })
            {
                Span<byte> b = raw.Slice(block++ * Codec_NVFP4.BlockBytes, Codec_NVFP4.BlockBytes);
                for (int s = 0; s < 4; s++) b[s] = (byte)(scale + 61 * s);
                for (int s = 0; s < 4; s++)
                {
                    for (int j = 0; j < 8; j++)
                    {
                        b[4 + s * 8 + j] = (byte)(((j + s + variant) & 15) | (((j + 8 + 3 * s + variant) & 15) << 4));
                    }
                }
            }
        }
        return packed;
    }

    /// <summary>Multiplies the weight by the identity: row m of the input is the unit vector e_m, so output[m, n] is the weight's value n x m.</summary>
    private static float[] ReadBack(CudaBackend backend, Tensor weight)
    {
        using Tensor identity = new(new TensorShape(1, Columns, Columns), DType.F32);
        identity.AsSpan<float>().Clear();
        for (int m = 0; m < Columns; m++) identity.AsSpan<float>()[m * Columns + m] = 1f;
        using Tensor product = new(new TensorShape(1, Columns, Rows), DType.F32);
        backend.Linear(product, identity, weight, null);
        return product.AsReadOnlySpan<float>().ToArray();
    }

    [CudaFact]
    public void TheGroupedExpertGemmsAreNotOfferedForNvfp4_BecauseTheyDoNotReadAPerViewScale()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.SupportsMoeExpertsGrouped(DType.Q8_0), "control: the grouped GEMMs serve a plain quantized type on this device");
        Assert.False(backend.SupportsMoeExpertsGrouped(DType.NVFP4));
    }

    [CudaFact]
    public void Kernel_MatchesTheHostCodec_ForEveryScaleByteAndNibble_AndTheOutputScaleRidesInTheAlpha()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.SupportsResidentQuant(DType.NVFP4), "the NVFP4 dequant kernel did not load");
        using Tensor weight = CoveringWeight();
        using Tensor wide = GgufDequantizer.Dequantize(weight, DType.F32);
        ReadOnlySpan<float> want = wide.AsReadOnlySpan<float>();

        float[] unscaled = ReadBack(backend, weight);
        float widest = 0f;
        for (int n = 0; n < Rows; n++)
        {
            for (int m = 0; m < Columns; m++)
            {
                widest = MathF.Max(widest, MathF.Abs(unscaled[m * Rows + n] - want[n * Columns + m]));
            }
        }
        output.WriteLine($"device against the host codec, {Rows} blocks (every scale byte): widest difference {widest:E3}");
        Assert.Equal(0f, widest);

        const float outputScale = 0.3f;
        weight.Fp8ScaleFactor = outputScale;
        float[] scaled = ReadBack(backend, weight);
        float widestScaled = 0f;
        for (int n = 0; n < Rows; n++)
        {
            for (int m = 0; m < Columns; m++)
            {
                float expected = want[n * Columns + m] * outputScale;
                widestScaled = MathF.Max(widestScaled, MathF.Abs(scaled[m * Rows + n] - expected) / MathF.Max(MathF.Abs(expected), 1e-30f));
            }
        }
        output.WriteLine($"with the output scale {outputScale}: widest relative difference {widestScaled:E3}");
        Assert.True(widestScaled <= 1e-6f, $"the output scale must act as an F32 multiply after the accumulate; widest relative difference {widestScaled:E3}");
    }
}
