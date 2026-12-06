using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using static HartsyInference.LLM.Tests.Ssm.SsmTestSupport;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The CUDA gated delta prefill for both output gates (silu for Qwen3.5, sigmoid for Qwen4) against
/// <see cref="GatedDeltaNetReference.DeltaScan"/>: output and carried state within 1e-4 absolute, on random inputs with
/// L2-normalised q and k as the model conditions them. Each test reports itself as skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class SsmDeltaPrefillGateGpuTests
{
    private const float Eps = 1e-6f;

    // Tiny: the Qwen4 fixture dims (2 key heads, 4 value heads, 16 wide, repeat 2).
    // Real: 16 key heads, 32 value heads, 128 wide, repeat 2.
    [CudaTheory]
    [InlineData(false, 3, 4, 16, 16, 2)]
    [InlineData(true, 3, 4, 16, 16, 2)]
    [InlineData(false, 64, 32, 128, 128, 2)]
    [InlineData(true, 64, 32, 128, 128, 2)]
    public void Cuda_MatchesHostReference(bool sigmoidGate, int seq, int hv, int sv, int sk, int repeat)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Scenario s = new(seq, hv, sv, sk, repeat, seed: seq * 131 + sk);
        Compare(backend, s, sigmoidGate);
        // Without the module the backend answers from the host reference and this test would pass without touching the device.
        Assert.True(backend.HasSsmDevicePrefill, "ssm_prefill_f32.ptx did not load; the device path did not run.");
    }

    private static void Compare(CudaBackend device, Scenario s, bool sigmoidGate)
    {
        using Tensor expectedOut = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor expectedState = Make(s.State0, s.Hv, s.Sv, s.Sk);
        GatedDeltaNetReference.DeltaScan(expectedOut, expectedState, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA,
            s.NormW, s.Hv, s.Sv, s.Sk, s.Repeat, Eps, sigmoidGate: sigmoidGate);

        using Tensor actualOut = new(new TensorShape(s.Seq, s.Hv * s.Sv), DType.F32);
        using Tensor actualState = Make(s.State0, s.Hv, s.Sv, s.Sk);
        if (sigmoidGate)
            device.SsmDeltaPrefillSigmoidGate(actualOut, actualState, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA,
                s.NormW, s.Hv, s.Sv, s.Sk, s.Repeat, Eps);
        else
            device.SsmDeltaPrefill(actualOut, actualState, s.Q, s.K, s.V, s.Z, s.AlphaRaw, s.BetaRaw, s.DtBias, s.SsmA,
                s.NormW, s.Hv, s.Sv, s.Sk, s.Repeat, Eps);
        device.OffloadActivation(actualOut);
        device.OffloadActivation(actualState);

        AssertClose(expectedOut.AsReadOnlySpan<float>(), actualOut.AsReadOnlySpan<float>(), "output");
        AssertClose(expectedState.AsReadOnlySpan<float>(), actualState.AsReadOnlySpan<float>(), "state");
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
            L2NormRows(q, sk, Eps);
            L2NormRows(k, sk, Eps);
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
    }
}
