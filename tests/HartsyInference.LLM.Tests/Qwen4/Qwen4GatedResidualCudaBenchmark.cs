using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Per-call time of one Qwen4 gated-residual read and write on CUDA at the real stream shape (4 groups of 2048, rank 256), one
/// decode row, host stream in and host results out as the trunk runs them: the composed ops (<see cref="HcGatedCompose"/>, the op
/// sequence the trunk ran before the fused op) against <see cref="IBackend.HcGatedRead"/> and <see cref="IBackend.HcGatedWrite"/>.
/// Opt-in (<c>HARTSY_QWEN4_GATED_BENCH=1</c>); prints only.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4GatedResidualCudaBenchmark(ITestOutputHelper output)
{
    private const int N = 4, Dim = 2048, Rank = 256, D = N * Dim;

    // HARTSY_QWEN4_GATED_CALLS shortens a run (a profiler pass); warmup is a tenth of the calls.
    private static readonly int Calls = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_GATED_CALLS"), out int c) ? c : 3000;
    private static readonly int Warmup = Math.Max(2, Calls / 10);

    [Fact]
    public void ReadAndWrite_PerCallTime()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_GATED_BENCH") != "1") return;
        int rows = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_GATED_ROWS"), out int t) ? t : 1;
        Random rng = new(5);
        float[] x = Fill(rng, rows * D, 1f), sub = Fill(rng, rows * Dim, 1f), inject = Fill(rng, rows * N, 1f);
        IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        try
        {
            using Tensor norm = HostMath.Tensor(Fill(rng, D, 0.1f).Select(v => 1f + v).ToArray(), D);
            using Tensor down = HostMath.Tensor(Fill(rng, Rank * D, 0.02f), Rank, D);
            using Tensor up = HostMath.Tensor(Fill(rng, D * Rank, 0.05f), D, Rank);
            using Tensor injectWeight = HostMath.Tensor(Fill(rng, N * D, 0.02f), N, D);
            // Resident as the trunk keeps them (Qwen4Model.PlaceResidentStages): the norm scale and inject weights sit below the size the
            // backend promotes on its own. The stream is a fresh host tensor per call, the worst case: in the trunk it stays on the device.
            if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_GATED_NO_PRELOAD") != "1") backend.PreloadWeights([norm, down, up, injectWeight]);
            float[] sink = new float[rows * D];
            void Read(bool fused)
            {
                using Tensor xT = HostMath.Tensor(x, rows, N, Dim);
                using Tensor mixedT = new(new TensorShape(rows, Dim), DType.F32);
                using Tensor injectT = new(new TensorShape(rows, N), DType.F32);
                if (fused) backend.HcGatedRead(mixedT, injectT, xT, norm, down, up, injectWeight, 1e-6f);
                else HcGatedCompose.Read(backend, mixedT, injectT, xT, norm, down, up, injectWeight, 1e-6f);
                mixedT.AsReadOnlySpan<float>().CopyTo(sink);
                injectT.AsReadOnlySpan<float>().CopyTo(sink.AsSpan(rows * Dim));
            }
            using Tensor xKept = HostMath.Tensor(x, rows, N, Dim);
            // The same stream tensor every call and no readback: the device work and the op's own host cost, without the transfers.
            void ReadOnDevice(bool fused)
            {
                using Tensor mixedT = new(new TensorShape(rows, Dim), DType.F32);
                using Tensor injectT = new(new TensorShape(rows, N), DType.F32);
                if (fused) backend.HcGatedRead(mixedT, injectT, xKept, norm, down, up, injectWeight, 1e-6f);
                else HcGatedCompose.Read(backend, mixedT, injectT, xKept, norm, down, up, injectWeight, 1e-6f);
            }
            void Write(bool fused)
            {
                using Tensor resT = HostMath.Tensor(x, rows, N, Dim);
                using Tensor subT = HostMath.Tensor(sub, rows, Dim);
                using Tensor injT = HostMath.Tensor(inject, rows, N);
                using Tensor outT = new(new TensorShape(rows, N, Dim), DType.F32);
                if (fused) backend.HcGatedWrite(outT, resT, subT, injT);
                else HcGatedCompose.Write(backend, outT, resT, subT, injT);
                outT.AsReadOnlySpan<float>().CopyTo(sink);
            }
            output.WriteLine($"rows {rows}");
            output.WriteLine($"composed read  {Time(backend, () => Read(false)),8:F1} us/call");
            output.WriteLine($"fused read     {Time(backend, () => Read(true)),8:F1} us/call");
            output.WriteLine($"composed read, kept stream, no readback {Time(backend, () => ReadOnDevice(false)),8:F1} us/call");
            output.WriteLine($"fused read, kept stream, no readback    {Time(backend, () => ReadOnDevice(true)),8:F1} us/call");
            output.WriteLine($"composed write {Time(backend, () => Write(false)),8:F1} us/call");
            output.WriteLine($"fused write    {Time(backend, () => Write(true)),8:F1} us/call");
        }
        finally
        {
            ((IDisposable)backend).Dispose();
        }
    }

    private static double Time(IBackend backend, Action call)
    {
        for (int i = 0; i < Warmup; i++) call();
        backend.Sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < Calls; i++) call();
        backend.Sync();
        return clock.Elapsed.TotalMilliseconds * 1000 / Calls;
    }

    private static float[] Fill(Random rng, int length, float scale)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 2 * scale;
        return values;
    }
}
