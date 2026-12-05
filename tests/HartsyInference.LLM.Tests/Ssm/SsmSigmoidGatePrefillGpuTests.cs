using System.Diagnostics;
using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The Qwen4 sigmoid-gate delta prefill on CUDA against <see cref="GatedDeltaNetReference.DeltaScan"/> with
/// <c>sigmoidGate: true</c>: the output and the carried state within 1e-4 absolute on random, L2-normalised q and k (the
/// model's own conditioning). Each test reports itself as skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class SsmSigmoidGatePrefillGpuTests
{
    private const float Tol = 1e-4f;
    private const float Eps = 1e-6f;

    private readonly ITestOutputHelper _output;
    public SsmSigmoidGatePrefillGpuTests(ITestOutputHelper output) => _output = output;

    // Qwen4 tiny fixture: 2 key heads, 4 value heads, 16-wide heads (repeat 2). Real Qwen4: 16 key heads, 32 value heads,
    // 128-wide heads (repeat 2).
    [CudaTheory]
    [InlineData(3, 4, 16, 16, 2)]
    [InlineData(4, 32, 128, 128, 2)]
    public void Cuda_SigmoidGate_MatchesHostReference(int seq, int hv, int sv, int sk, int repeat)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Scenario s = new(seq, hv, sv, sk, repeat, seed: seq * 131 + sk);
        Compare(backend, s);
        // Without the entry the backend answers from the host reference and this test would pass without touching the device.
        Assert.True(KernelsOf(backend)?.HasSsmSigmoidGateKernel == true,
            "ssm_gated_norm_sigmoid_prefill_f32 did not load; the device path did not run.");
    }

    [CudaFact]
    public void Cuda_SigmoidGate_RealDims_TimingVersusHost()
    {
        const int seq = 64, hv = 32, sv = 128, sk = 128, repeat = 2, runs = 5;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Scenario s = new(seq, hv, sv, sk, repeat, seed: 7);
        // Warm up: module load, first launch and the host reference's thread pool.
        Run(backend, s);
        Run(backend, s);
        double[] device = new double[runs], host = new double[runs];
        for (int i = 0; i < runs; i++)
        {
            device[i] = Time(() => Run(backend, s));
            host[i] = Time(() => HostRun(s));
        }
        Array.Sort(device);
        Array.Sort(host);
        _output.WriteLine($"seq={seq} hv={hv} sv={sv} sk={sk}: device {device[runs / 2]:F2} ms/call (median of {runs}, " +
            $"includes host-to-device copies and the output sync), host reference {host[runs / 2]:F2} ms/call.");
    }

    private static void Run(CudaBackend backend, Scenario s)
    {
        using Tensor output = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor state = Make(s.State0, s.Hv, s.Sv, s.Sk);
        backend.SsmDeltaPrefillSigmoidGate(output, state, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA, s.NormW,
            s.Hv, s.Sv, s.Sk, s.Repeat, Eps);
        backend.OffloadActivation(output);
        backend.OffloadActivation(state);
    }

    private static void HostRun(Scenario s)
    {
        using Tensor output = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor state = Make(s.State0, s.Hv, s.Sv, s.Sk);
        GatedDeltaNetReference.DeltaScan(output, state, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA, s.NormW,
            s.Hv, s.Sv, s.Sk, s.Repeat, Eps, sigmoidGate: true);
    }

    private static double Time(Action action)
    {
        long start = Stopwatch.GetTimestamp();
        action();
        return Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    }

    private static void Compare(IBackend device, Scenario s)
    {
        using Tensor expectedOut = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor expectedState = Make(s.State0, s.Hv, s.Sv, s.Sk);
        GatedDeltaNetReference.DeltaScan(expectedOut, expectedState, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA,
            s.NormW, s.Hv, s.Sv, s.Sk, s.Repeat, Eps, sigmoidGate: true);

        using Tensor actualOut = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor actualState = Make(s.State0, s.Hv, s.Sv, s.Sk);
        device.SsmDeltaPrefillSigmoidGate(actualOut, actualState, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA,
            s.NormW, s.Hv, s.Sv, s.Sk, s.Repeat, Eps);
        device.OffloadActivation(actualOut);
        device.OffloadActivation(actualState);

        AssertClose(expectedOut.AsReadOnlySpan<float>(), actualOut.AsReadOnlySpan<float>(), "output");
        AssertClose(expectedState.AsReadOnlySpan<float>(), actualState.AsReadOnlySpan<float>(), "state");
    }

    private static CudaKernels? KernelsOf(CudaBackend backend)
        => (CudaKernels?)typeof(CudaBackend).GetField("_kernels", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(backend);

    private static void AssertClose(ReadOnlySpan<float> want, ReadOnlySpan<float> got, string what)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(want[i] - got[i]) <= Tol, $"{what}[{i}] want {want[i]} got {got[i]}");
    }

    private static Tensor Make(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static float[] Floats(Random rng, int n, float lo, float hi)
    {
        float[] values = new float[n];
        for (int i = 0; i < n; i++) values[i] = lo + (float)rng.NextDouble() * (hi - lo);
        return values;
    }

    /// <summary>One random prefill: q and k are L2-normalised per key head, ssmA stays negative, as the model's own tensors are.</summary>
    private sealed class Scenario : IDisposable
    {
        public readonly int Seq, Hv, Sv, Sk, Repeat;
        public readonly float[] State0;
        public readonly Tensor Q, K, V, Z, AlphaRaw, BetaRaw, DtBias, SsmA, NormW;

        public Scenario(int seq, int hv, int sv, int sk, int repeat, int seed)
        {
            Seq = seq; Hv = hv; Sv = sv; Sk = sk; Repeat = repeat;
            Random rng = new(seed);
            int keyHeads = hv / repeat;
            float[] q = Floats(rng, seq * keyHeads * sk, -1f, 1f);
            float[] k = Floats(rng, seq * keyHeads * sk, -1f, 1f);
            L2NormRows(q, sk);
            L2NormRows(k, sk);
            Q = Make(q, seq, keyHeads * sk);
            K = Make(k, seq, keyHeads * sk);
            V = Make(Floats(rng, seq * hv * sv, -1f, 1f), seq, hv * sv);
            Z = Make(Floats(rng, seq * hv * sv, -2f, 2f), seq, hv * sv);
            AlphaRaw = Make(Floats(rng, seq * hv, -1f, 1f), seq, hv);
            BetaRaw = Make(Floats(rng, seq * hv, -2f, 2f), seq, hv);
            DtBias = Make(Floats(rng, hv, -1f, 1f), hv);
            SsmA = Make(Floats(rng, hv, -1.5f, -0.1f), hv);
            NormW = Make(Floats(rng, sv, 0.5f, 1.5f), sv);
            State0 = Floats(rng, hv * sv * sk, -0.1f, 0.1f);
        }

        public void Dispose()
        {
            Q.Dispose(); K.Dispose(); V.Dispose(); Z.Dispose(); AlphaRaw.Dispose(); BetaRaw.Dispose(); DtBias.Dispose();
            SsmA.Dispose(); NormW.Dispose();
        }

        private static void L2NormRows(float[] x, int rowLen)
        {
            for (int r = 0; r < x.Length / rowLen; r++)
            {
                float sumSq = 0f;
                for (int c = 0; c < rowLen; c++) sumSq += x[r * rowLen + c] * x[r * rowLen + c];
                float inv = 1f / MathF.Sqrt(sumSq + Eps);
                for (int c = 0; c < rowLen; c++) x[r * rowLen + c] *= inv;
            }
        }
    }
}
