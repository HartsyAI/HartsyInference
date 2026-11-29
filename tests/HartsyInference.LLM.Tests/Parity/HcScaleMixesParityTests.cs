using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>HcScaleMixesByRms: the CPU reference against the CUDA kernel, for both RMS-epsilon placements and ERNIE-5.5's real
/// stream width (hc 4 by hidden 4096), where the block-tree reduction and the sequential sum differ only by rounding.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class HcScaleMixesParityTests
{
    [CudaTheory]
    [InlineData(1, 16384, 24, true, 1e-6f)]     // ERNIE decode row, 1 + 4 + 16 mixes, eps outside the sqrt
    [InlineData(1, 16384, 24, true, 0.5f)]      // the same with an eps large enough to tell the two placements apart
    [InlineData(1, 16384, 24, false, 0.5f)]     // DeepSeek-V4.1's eps inside the sqrt, same large eps
    [InlineData(13, 16384, 24, true, 1e-6f)]    // a 13-token prefill
    [InlineData(5, 16384, 24, false, 1e-6f)]
    [InlineData(3, 300, 7, true, 0.5f)]         // a row that is not a multiple of the block size
    [InlineData(2, 100, 7, false, 0.5f)]        // a row shorter than the block
    [InlineData(2, 512, 300, true, 0.5f)]       // width above the block size: the strided write loop runs more than once
    public void Cuda_ScaleMixesByRms_MatchesCpuReference(int tokens, int n, int width, bool epsOutsideSqrt, float eps)
    {
        using IBackend device = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using CpuBackend cpu = new();
        Random rng = new(tokens * 31 + n + width);
        float[] x = Values(rng, tokens * n, 2f);
        float[] mixes = Values(rng, tokens * width, 1f);

        using Tensor xT = Make(x, tokens, n);
        using Tensor mixT = Make(mixes, tokens, width);
        using Tensor expected = new(new TensorShape(tokens, width), DType.F32);
        using Tensor actual = new(new TensorShape(tokens, width), DType.F32);
        HcReference.ScaleMixesByRms(expected, mixT, xT, eps, epsOutsideSqrt);
        device.HcScaleMixesByRms(actual, mixT, xT, eps, epsOutsideSqrt);

        ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>(), got = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(want[i] - got[i]) <= 1e-5f * MathF.Max(1f, MathF.Abs(want[i])),
                $"element {i} (token {i / width}): expected {want[i]}, got {got[i]}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Cpu_ScaleMixesByRms_MatchesTheFormula(bool epsOutsideSqrt)
    {
        using CpuBackend cpu = new();
        float[] x = [3f, 4f, 0f, 0f];           // mean square 6.25
        float[] mixes = [2f, -1f];
        const float eps = 0.5f;
        using Tensor xT = Make(x, 1, 4);
        using Tensor mixT = Make(mixes, 1, 2);
        using Tensor output = new(new TensorShape(1, 2), DType.F32);
        cpu.HcScaleMixesByRms(output, mixT, xT, eps, epsOutsideSqrt);

        float scale = epsOutsideSqrt ? 1f / (MathF.Sqrt(6.25f) + eps) : 1f / MathF.Sqrt(6.25f + eps);
        ReadOnlySpan<float> got = output.AsReadOnlySpan<float>();
        Assert.Equal(2f * scale, got[0], 6);
        Assert.Equal(-1f * scale, got[1], 6);
    }

    private static float[] Values(Random rng, int count, float amplitude)
    {
        float[] v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)((rng.NextDouble() * 2 - 1) * amplitude);
        return v;
    }

    private static Tensor Make(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }
}
