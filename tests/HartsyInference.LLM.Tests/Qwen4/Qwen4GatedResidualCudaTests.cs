using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The fused CUDA gated residual (<see cref="IBackend.HcGatedRead"/>, <see cref="IBackend.HcGatedWrite"/>) against the composed
/// ops on the same device and against <see cref="GatedResidualHost"/>, at Qwen4's stream shape (4 groups of 2048, rank 256). Tolerance:
/// every element of the fused result within 1e-5 of the largest magnitude of the host result (F32 dots of 8,192 and 256 terms summed in
/// another order). The composed ops are held to 2e-4: their multi-row projections run the library GEMM, which lands up to about 1.1e-4
/// from the host on the inject weights.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4GatedResidualCudaTests
{
    private const int N = 4, Dim = 2048, Rank = 256, D = N * Dim;
    private const float Tolerance = 1e-5f, ComposedTolerance = 2e-4f;

    [CudaFact]
    public void Read_OneRowWithInject() => AssertRead(1, true, Dim, Rank, fused: true);

    [CudaFact]
    public void Read_EightRowsWithInject() => AssertRead(8, true, Dim, Rank, fused: true);

    [CudaFact]
    public void Read_OneRowWithoutInject() => AssertRead(1, false, Dim, Rank, fused: true);

    [CudaFact]
    public void Read_EightRowsWithoutInject() => AssertRead(8, false, Dim, Rank, fused: true);

    // More rows than the fused kernels hold (the many-row passes around the library GEMMs), and a group width that is not a multiple
    // of 4 (the composed path).
    [CudaFact]
    public void Read_ComposedFallbacks()
    {
        AssertRead(9, true, Dim, Rank, fused: false);
        AssertRead(2, true, 37, 9, fused: false);
    }

    // A prefill pass's worth of rows: the many-row passes, held to the composed tolerance (the same library GEMMs).
    [CudaFact]
    public void Read_ManyRows()
    {
        AssertRead(300, true, Dim, Rank, fused: false);
        AssertRead(130, false, Dim, Rank, fused: false);
    }

    [CudaFact]
    public void Write_OneAndEightRows()
    {
        foreach (int rows in (int[])[1, 8])
        {
            Random rng = new(rows);
            float[] res = Fill(rng, rows * D, 1f), sub = Fill(rng, rows * Dim, 1f), inject = Fill(rng, rows * N, 1f);
            float[] want = new float[rows * D];
            for (int t = 0; t < rows; t++)
                GatedResidualHost.Write(res.AsSpan(t * D, D), inject.AsSpan(t * N, N), sub.AsSpan(t * Dim, Dim), N, Dim, want.AsSpan(t * D, D));
            CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            IBackend backend = cuda;
            try
            {
                Assert.True(cuda.HcGatedReadIsFused(1, N, Dim, Rank), "hc_gated.ptx did not load.");
                using Tensor resT = HostMath.Tensor(res, rows, N, Dim);
                using Tensor subT = HostMath.Tensor(sub, rows, Dim);
                using Tensor injT = HostMath.Tensor(inject, rows, N);
                using Tensor fused = new(new TensorShape(rows, N, Dim), DType.F32);
                using Tensor composed = new(new TensorShape(rows, N, Dim), DType.F32);
                backend.HcGatedWrite(fused, resT, subT, injT);
                HcGatedCompose.Write(backend, composed, resT, subT, injT);
                AssertClose(want, fused.AsReadOnlySpan<float>().ToArray(), "fused write");
                AssertClose(want, composed.AsReadOnlySpan<float>().ToArray(), "composed write", ComposedTolerance);
            }
            finally
            {
                ((IDisposable)backend).Dispose();
            }
        }
    }

    private static void AssertRead(int rows, bool withInject, int dim, int rank, bool fused)
    {
        int width = N * dim;
        Random rng = new(rows * 31 + (withInject ? 1 : 0));
        float[] x = Fill(rng, rows * width, 1f), norm = Fill(rng, width, 0.1f), down = Fill(rng, rank * width, 0.02f);
        float[] up = Fill(rng, width * rank, 0.05f), injectWeight = withInject ? Fill(rng, N * width, 0.02f) : [];
        float[] wantMixed = new float[rows * dim], wantInject = new float[withInject ? rows * N : 0];
        float[] scratch = new float[GatedResidualHost.ScratchLength(N, dim, rank)];
        for (int t = 0; t < rows; t++)
            GatedResidualHost.Read(x.AsSpan(t * width, width), N, dim, rank, 1e-6f, norm, down, up, injectWeight, wantMixed.AsSpan(t * dim, dim),
                withInject ? wantInject.AsSpan(t * N, N) : default, scratch);

        CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend backend = cuda;
        try
        {
            // The route under test: a missing module would otherwise pass this test on the composed ops.
            Assert.Equal(fused, cuda.HcGatedReadIsFused(rows, N, dim, rank));
            float[][] results = new float[2][];
            using Tensor xT = HostMath.Tensor(x, rows, N, dim);
            float[] folded = new float[width];
            for (int c = 0; c < width; c++) folded[c] = 1f + norm[c];
            using Tensor normT = HostMath.Tensor(folded, width);
            using Tensor downT = HostMath.Tensor(down, rank, width);
            using Tensor upT = HostMath.Tensor(up, width, rank);
            using Tensor? injectWT = withInject ? HostMath.Tensor(injectWeight, N, width) : null;
            foreach (bool op in (bool[])[true, false])
            {
                using Tensor mixed = new(new TensorShape(rows, dim), DType.F32);
                using Tensor? inject = withInject ? new Tensor(new TensorShape(rows, N), DType.F32) : null;
                if (op) backend.HcGatedRead(mixed, inject, xT, normT, downT, upT, injectWT, 1e-6f);
                else HcGatedCompose.Read(backend, mixed, inject, xT, normT, downT, upT, injectWT, 1e-6f);
                string label = (op && fused ? "fused" : "composed") + $" read, {rows} rows";
                float tolerance = op && fused ? Tolerance : ComposedTolerance;
                AssertClose(wantMixed, mixed.AsReadOnlySpan<float>().ToArray(), label + ", mixed", tolerance);
                if (inject is not null) AssertClose(wantInject, inject.AsReadOnlySpan<float>().ToArray(), label + ", inject", tolerance);
                results[op ? 0 : 1] = mixed.AsReadOnlySpan<float>().ToArray();
            }
            AssertClose(results[1], results[0], $"op against composed, {rows} rows", ComposedTolerance);
        }
        finally
        {
            ((IDisposable)backend).Dispose();
        }
    }

    private static void AssertClose(float[] want, float[] got, string label, float tolerance = Tolerance)
    {
        Assert.Equal(want.Length, got.Length);
        float scale = 0f, worst = 0f;
        for (int i = 0; i < want.Length; i++) scale = MathF.Max(scale, MathF.Abs(want[i]));
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(got[i] - want[i]));
        Assert.True(worst <= tolerance * scale, $"{label}: worst |diff| {worst:G4} over max |want| {scale:G4} exceeds {tolerance:G2} relative.");
    }

    private static float[] Fill(Random rng, int length, float scale)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 2 * scale;
        return values;
    }
}
