using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The backend gated-residual read and write (<see cref="Qwen4GatedRead"/>, the composed default of the HcGated ops) against
/// <see cref="GatedResidualHost"/> on the CPU backend, for one row and for many rows; the stream is left as it was.</summary>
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
        float[] scratch = new float[GatedResidualHost.ScratchLength(N, Dim, Rank)];
        for (int t = 0; t < rows; t++)
            GatedResidualHost.Read(x.AsSpan(t * D, D), N, Dim, Rank, 1e-6f, norm, down, up, injectWeight, wantMixed.AsSpan(t * Dim, Dim),
                withInject ? wantInject.AsSpan(t * N, N) : default, scratch);

        using CpuBackend backend = new();
        using Tensor downT = HostMath.Tensor(down, Rank, D);
        using Tensor upT = HostMath.Tensor(up, D, Rank);
        using Tensor? injectT = withInject ? HostMath.Tensor(injectWeight, N, D) : null;
        float[] folded = new float[D];
        for (int c = 0; c < D; c++) folded[c] = 1f + norm[c];
        using Tensor foldedT = HostMath.Tensor(folded, D);
        using Tensor stream = HostMath.Tensor(x, rows, N, Dim);
        (Tensor mixed, Tensor? inject) = Qwen4GatedRead.Read(backend, stream, rows, N, Dim, 1e-6f, foldedT, downT, upT, injectT);
        using Tensor mixedT = mixed;
        using Tensor? injectOut = inject;
        float[] gotMixed = mixedT.AsReadOnlySpan<float>().ToArray();
        float[] gotInject = injectOut is null ? [] : injectOut.AsReadOnlySpan<float>().ToArray();
        Assert.Equal(new TensorShape(rows, N, Dim), stream.Shape);
        Assert.Equal(x, stream.AsReadOnlySpan<float>().ToArray());

        Assert.All(Enumerable.Range(0, gotMixed.Length), i => Assert.InRange(MathF.Abs(gotMixed[i] - wantMixed[i]), 0f, 1e-5f));
        Assert.All(Enumerable.Range(0, gotInject.Length), i => Assert.InRange(MathF.Abs(gotInject[i] - wantInject[i]), 0f, 1e-5f));
    }

    [Fact]
    public void Write_MatchesTheHostWrite()
    {
        const int Rows = 3, N = 4, Dim = 37, D = N * Dim;
        Random rng = new(12);
        float[] res = Fill(rng, Rows * D), sub = Fill(rng, Rows * Dim), inject = Fill(rng, Rows * N);
        float[] want = new float[Rows * D];
        for (int t = 0; t < Rows; t++)
            GatedResidualHost.Write(res.AsSpan(t * D, D), inject.AsSpan(t * N, N), sub.AsSpan(t * Dim, Dim), N, Dim, want.AsSpan(t * D, D));
        using CpuBackend backend = new();
        using Tensor got = Qwen4GatedRead.Write(backend, HostMath.Tensor(res, Rows, N, Dim), HostMath.Tensor(inject, Rows, N),
            HostMath.Tensor(sub, Rows, Dim), Rows, N, Dim);
        Assert.Equal(want, got.AsReadOnlySpan<float>().ToArray());
    }

    private static float[] Fill(Random rng, int length)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        return values;
    }
}
