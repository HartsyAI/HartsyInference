using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using static HartsyInference.LLM.Tests.Ssm.SsmTestSupport;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The CUDA Gated DeltaNet step (<see cref="IBackend.SsmGatedDeltaStep"/>, two launches) against the ops it stands for on the same
/// device (<see cref="IBackend.ComposeSsmGatedDeltaStep"/>: the concatenation, the conv and split, the delta scan): every step's output, the
/// carried state and the conv carry must be the same bits, over several steps from a random state, for both output gates, at the Qwen4 shape
/// and a tiny one. Each test reports itself as skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class SsmGatedDeltaStepGpuTests
{
    private const float L2Eps = 1e-6f, NormEps = 1e-6f;
    private const int Steps = 6;

    // Qwen4: 16 key heads, 32 value heads, 128 wide, conv kernel 4. Tiny: 2 key heads, 4 value heads, 16 wide.
    [CudaTheory]
    [InlineData(true, 16, 32, 128, 128, 4)]
    [InlineData(false, 16, 32, 128, 128, 4)]
    [InlineData(true, 2, 4, 16, 16, 4)]
    [InlineData(false, 2, 4, 16, 16, 3)]
    public void FusedStep_GivesTheComposedOpsBits(bool sigmoidGate, int kHeads, int hv, int sv, int sk, int kernel)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.HasSsmDecodeStep, "ssm_decode_step_f32.ptx did not load; the fused step did not run.");
        int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
        Random rng = new(kHeads * 1009 + sk * 31 + kernel + (sigmoidGate ? 7 : 0));
        float[] state0 = Floats(rng, hv * sv * sk, -0.1f, 0.1f), history0 = Floats(rng, (kernel - 1) * convDim, -1f, 1f);
        using Tensor convW = Make(rng, convDim * kernel, -0.5f, 0.5f, convDim, kernel);
        using Tensor dtBias = Make(rng, hv, -1f, 1f, hv);
        using Tensor ssmA = Make(rng, hv, -1.5f, -0.1f, hv);
        using Tensor normW = Make(rng, sv, 0.5f, 1.5f, sv);
        using Tensor fusedState = Make((float[])state0.Clone(), hv, sv, sk);
        using Tensor fusedHistory = Make((float[])history0.Clone(), kernel - 1, convDim);
        using Tensor composedState = Make((float[])state0.Clone(), hv, sv, sk);
        using Tensor composedHistory = Make((float[])history0.Clone(), kernel - 1, convDim);
        float qScale = 1f / MathF.Sqrt(sk);
        for (int step = 0; step < Steps; step++)
        {
            using Tensor qk = Make(rng, 2 * keyDim, -2f, 2f, 1, 2 * keyDim);
            using Tensor v = Make(rng, valueDim, -2f, 2f, 1, valueDim);
            using Tensor z = Make(rng, valueDim, -3f, 3f, 1, valueDim);
            using Tensor alpha = Make(rng, hv, -2f, 2f, 1, hv);
            using Tensor beta = Make(rng, hv, -3f, 3f, 1, hv);
            using Tensor fusedOut = new(new TensorShape(1, valueDim), DType.F32);
            using Tensor composedOut = new(new TensorShape(1, valueDim), DType.F32);
            backend.SsmGatedDeltaStep(fusedOut, fusedState, fusedHistory, qk, v, z, alpha, beta, convW, dtBias, ssmA, normW, kernel, kHeads, sk,
                hv, sv, L2Eps, qScale, NormEps, sigmoidGate);
            IBackend.ComposeSsmGatedDeltaStep(backend, composedOut, composedState, composedHistory, qk, v, z, alpha, beta, convW, dtBias, ssmA,
                normW, kernel, kHeads, sk, hv, sv, L2Eps, qScale, NormEps, sigmoidGate);
            backend.OffloadActivation(fusedOut);
            backend.OffloadActivation(composedOut);
            AssertSameBits(composedOut.AsReadOnlySpan<float>(), fusedOut.AsReadOnlySpan<float>(), $"step {step} output");
        }
        backend.OffloadActivation(fusedState);
        backend.OffloadActivation(composedState);
        backend.OffloadActivation(fusedHistory);
        backend.OffloadActivation(composedHistory);
        AssertSameBits(composedState.AsReadOnlySpan<float>(), fusedState.AsReadOnlySpan<float>(), "state");
        AssertSameBits(composedHistory.AsReadOnlySpan<float>(), fusedHistory.AsReadOnlySpan<float>(), "conv carry");
        Assert.Contains(fusedState.AsReadOnlySpan<float>().ToArray(), x => x != 0f);
    }

    private static void AssertSameBits(ReadOnlySpan<float> want, ReadOnlySpan<float> got, string what)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
                Assert.Fail($"{what}[{i}]: the composed ops give {want[i]:R}, the fused step {got[i]:R}.");
        }
    }
}
