using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The backend gated-residual read against <see cref="GatedResidualHost.ReadRows"/> on the CPU backend, for one row and for
/// many rows.</summary>
public sealed class Qwen4GatedReadBackendTests
{
    [Theory]
    [InlineData(1, true)]
    [InlineData(150, true)]
    [InlineData(70, false)]
    public void Read_MatchesTheHostRead(int rows, bool withInject)
    {
        const int N = 4, Dim = 37, Rank = 9, D = N * Dim;
        Random rng = new(11);
        float[] x = Fill(rng, rows * D), norm = Fill(rng, D), down = Fill(rng, Rank * D), up = Fill(rng, D * Rank);
        float[] injectWeight = withInject ? Fill(rng, N * D) : [];

        float[] wantMixed = new float[rows * Dim], wantInject = new float[withInject ? rows * N : 0];
        GatedResidualHost.ReadRows(x, rows, N, Dim, Rank, 1e-6f, norm, down, up, injectWeight, wantMixed, wantInject);

        using CpuBackend backend = new();
        using Tensor downT = HostMath.Tensor(down, Rank, D);
        using Tensor upT = HostMath.Tensor(up, D, Rank);
        using Tensor? injectT = withInject ? HostMath.Tensor(injectWeight, N, D) : null;
        float[] folded = new float[D];
        for (int c = 0; c < D; c++) folded[c] = 1f + norm[c];
        using Tensor foldedT = HostMath.Tensor(folded, D);
        using Tensor onesT = HostMath.Tensor(Enumerable.Repeat(1f, Dim).ToArray(), Dim);
        float[] meanRows = new float[rows * N];
        Array.Fill(meanRows, 1f / N);
        using Tensor meanT = HostMath.Tensor(meanRows, rows, N);
        Tensor stream = HostMath.Tensor(x, rows, N, Dim);
        (Tensor mixed, Tensor? inject) = Qwen4GatedRead.Read(backend, ref stream, rows, N, Dim, Rank, 1e-6f, onesT, foldedT, downT, upT, injectT, meanT);
        using Tensor streamBack = stream;
        using Tensor mixedT = mixed;
        float[] gotMixed = mixedT.AsReadOnlySpan<float>().ToArray();
        float[] gotInject = inject is null ? [] : inject.AsReadOnlySpan<float>().ToArray();
        inject?.Dispose();
        Assert.Equal(new TensorShape(rows, N, Dim), streamBack.Shape);
        Assert.Equal(x, streamBack.AsReadOnlySpan<float>().ToArray());

        Assert.All(Enumerable.Range(0, gotMixed.Length), i => Assert.InRange(MathF.Abs(gotMixed[i] - wantMixed[i]), 0f, 1e-5f));
        Assert.All(Enumerable.Range(0, gotInject.Length), i => Assert.InRange(MathF.Abs(gotInject[i] - wantInject[i]), 0f, 1e-5f));
    }

    private static float[] Fill(Random rng, int length)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        return values;
    }
}
