using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tests.Residency;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

public sealed class HeadRmsNormTests
{
    private const int Heads = 4, HeadDim = 8, Tokens = 5;
    private static readonly IBackend Backend = new CpuBackend();

    [Fact]
    public void Apply_FlatGammaReusesTheNormalizedDeviceBuffer()
    {
        using ArrayResidency device = new();
        IBackend backend = DispatchProxy.Create<IBackend, ResidentNormBackend>();
        ResidentNormBackend recorder = (ResidentNormBackend)backend;
        recorder.Device = device;
        using HeadRmsNorm norm = new(HeadDim);
        using Tensor heads = new(new TensorShape(1, Tokens, Heads, HeadDim), DType.F32);
        using Tensor gamma = new(new TensorShape(Heads * HeadDim), DType.F32);
        TensorShape flat = new(1, Tokens, Heads * HeadDim);

        using Tensor result = norm.Apply(backend, heads, gamma, flat);

        Assert.Equal(flat, recorder.AffineShape);
        Assert.Equal(0, device.D2hSyncCount);
        Assert.Same(recorder.Normalized, recorder.AffineInput);
        Assert.Equal(1, device.Freed);
    }

    /// <summary>Records the buffer passed between the two operations using the shared residency cache.</summary>
    public class ResidentNormBackend : DispatchProxy
    {
        internal ArrayResidency Device { get; set; } = null!;
        internal float[]? Normalized { get; private set; }
        internal float[]? AffineInput { get; private set; }
        internal TensorShape AffineShape { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod!.Name)
            {
                case nameof(IBackend.RmsNorm):
                    Normalized = Device.Produce((Tensor)args![0]!, new float[Tokens * Heads * HeadDim]);
                    break;
                case nameof(IBackend.AffineBroadcastLastDim):
                    Tensor input = (Tensor)args![1]!;
                    AffineShape = input.Shape;
                    AffineInput = Device.CopyToDevice(input);
                    break;
                default:
                    throw new NotSupportedException(targetMethod.Name);
            }
            return null;
        }
    }

    [Fact]
    public void Apply_IsNormalizeTimesSqrtDimTimesGamma_OnAFlatGamma()
    {
        using HeadRmsNorm norm = new(HeadDim);
        Random rng = new(1);
        float[] x = Fill(rng, Tokens * Heads * HeadDim, 2f), gamma = Fill(rng, Heads * HeadDim, 1f);
        using Tensor heads = new(new TensorShape(1, Tokens, Heads, HeadDim), DType.F32);
        x.CopyTo(heads.AsSpan<float>());
        using Tensor g = new(new TensorShape(Heads * HeadDim), DType.F32);
        gamma.CopyTo(g.AsSpan<float>());

        using Tensor result = norm.Apply(Backend, heads, g, new TensorShape(1, Tokens, Heads * HeadDim));

        Assert.Equal(new TensorShape(1, Tokens, Heads * HeadDim), result.Shape);
        ReadOnlySpan<float> got = result.AsReadOnlySpan<float>();
        for (int t = 0; t < Tokens; t++)
            for (int h = 0; h < Heads; h++)
            {
                int row = (t * Heads + h) * HeadDim;
                double sq = 0;
                for (int d = 0; d < HeadDim; d++) sq += x[row + d] * (double)x[row + d];
                double inv = Math.Sqrt(HeadDim) / Math.Sqrt(sq);   // F.normalize(x) * sqrt(D)
                for (int d = 0; d < HeadDim; d++)
                    Assert.Equal(x[row + d] * inv * gamma[h * HeadDim + d], got[row + d], 4);
            }
    }

    [Fact]
    public void Apply_KeepsAnAllZeroHeadZero()
    {
        using HeadRmsNorm norm = new(HeadDim);
        using Tensor heads = new(new TensorShape(1, 1, 1, HeadDim), DType.F32);
        using Tensor gamma = new(new TensorShape(HeadDim), DType.F32);
        gamma.AsSpan<float>().Fill(3f);

        using Tensor result = norm.Apply(Backend, heads, gamma);

        foreach (float v in result.AsReadOnlySpan<float>()) Assert.Equal(0f, v);
    }

    [Fact]
    public void Apply_RefusesAGammaShapeOfTheWrongSizeBeforeConsumingAnything()
    {
        using HeadRmsNorm norm = new(HeadDim);
        using Tensor heads = new(new TensorShape(1, Tokens, Heads, HeadDim), DType.F32);
        using Tensor g = new(new TensorShape(Heads * HeadDim), DType.F32);

        Assert.Throws<ArgumentException>(() => norm.Apply(Backend, heads, g, new TensorShape(1, Tokens + 1, Heads * HeadDim)));

        // The input is still the caller's: a refusal is not a consume.
        Assert.Equal(new TensorShape(1, Tokens, Heads, HeadDim), heads.Shape);
        _ = heads.AsReadOnlySpan<float>();
    }

    [Fact]
    public void Apply_ConsumesItsInput()
    {
        using HeadRmsNorm norm = new(HeadDim);
        Tensor heads = new(new TensorShape(1, 2, 1, HeadDim), DType.F32);
        heads.AsSpan<float>().Fill(1f);
        using Tensor gamma = new(new TensorShape(HeadDim), DType.F32);
        gamma.AsSpan<float>().Fill(1f);

        norm.Apply(Backend, heads, gamma).Dispose();

        Assert.Throws<ObjectDisposedException>(() => heads.AsSpan<float>());
    }

    [Fact]
    public void Apply_AfterDispose_Throws()
    {
        HeadRmsNorm norm = new(HeadDim);
        norm.Dispose();
        using Tensor heads = new(new TensorShape(1, 1, 1, HeadDim), DType.F32);
        using Tensor gamma = new(new TensorShape(HeadDim), DType.F32);

        Assert.Throws<ObjectDisposedException>(() => norm.Apply(Backend, heads, gamma));
    }

    private static float[] Fill(Random rng, int n, float scale)
    {
        float[] v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return v;
    }
}
