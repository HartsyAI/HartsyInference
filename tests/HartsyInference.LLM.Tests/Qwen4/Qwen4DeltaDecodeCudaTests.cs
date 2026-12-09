using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The fused Gated DeltaNet decode step (<see cref="IBackend.SsmGatedDeltaDecode"/>) on CUDA against the composed ops on the CPU (the host
/// reference), at the real 35B-A3B shapes (16 key heads and 32 value heads of 128, conv kernel 4), for both output gates and over several
/// steps, so the carried state and conv history feed back. Tolerance: output, state and history within 1e-4 of their largest magnitude.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4DeltaDecodeCudaTests
{
    private const int KHeads = 16, Sk = 128, Hv = 32, Sv = 128, Kernel = 4, Steps = 4;
    private const int KeyDim = KHeads * Sk, ValueDim = Hv * Sv, ConvDim = 2 * KeyDim + ValueDim, Width = ConvDim + ValueDim + 2 * Hv;
    private const float Tolerance = 1e-4f;

    [CudaFact]
    public void Fused_MatchesTheHostSteps_SigmoidGate() => AssertSteps(sigmoidGate: true);

    [CudaFact]
    public void Fused_MatchesTheHostSteps_SiluGate() => AssertSteps(sigmoidGate: false);

    private static void AssertSteps(bool sigmoidGate)
    {
        Random rng = new(sigmoidGate ? 1 : 2);
        float[] convW = Fill(rng, ConvDim * Kernel, 0.5f), dtBias = Fill(rng, Hv, 1f), normW = Fill(rng, Sv, 1f);
        float[] ssmA = new float[Hv];
        for (int h = 0; h < Hv; h++) ssmA[h] = -MathF.Exp((float)rng.NextDouble());
        float[] state0 = Fill(rng, Hv * Sv * Sk, 0.1f), history0 = Fill(rng, (Kernel - 1) * ConvDim, 1f);
        float[][] rows = new float[Steps][];
        for (int s = 0; s < Steps; s++) rows[s] = Fill(rng, Width, 2f);

        using CpuBackend cpu = new();
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        Assert.True(cuda.SsmGatedDeltaDecodeIsFused(Sk, Sv), "ssm_decode_fused_f32.ptx did not load.");
        (float[] Out, float[] State, float[] History) want = Run(cpu, rows, state0, history0, convW, dtBias, ssmA, normW, sigmoidGate);
        (float[] Out, float[] State, float[] History) got = Run(cuda, rows, state0, history0, convW, dtBias, ssmA, normW, sigmoidGate);
        AssertClose(want.Out, got.Out, "output");
        AssertClose(want.State, got.State, "state");
        AssertClose(want.History, got.History, "history");
    }

    private static (float[] Out, float[] State, float[] History) Run(IBackend be, float[][] rows, float[] state0, float[] history0, float[] convW,
        float[] dtBias, float[] ssmA, float[] normW, bool sigmoidGate)
    {
        using Tensor state = HostMath.Tensor(state0, Hv, Sv, Sk);
        using Tensor history = HostMath.Tensor(history0, Kernel - 1, ConvDim);
        using Tensor w = HostMath.Tensor(convW, ConvDim, Kernel), dt = HostMath.Tensor(dtBias, Hv), a = HostMath.Tensor(ssmA, Hv), nw = HostMath.Tensor(normW, Sv);
        float[] outs = new float[Steps * ValueDim];
        for (int s = 0; s < Steps; s++)
        {
            using Tensor row = HostMath.Tensor(rows[s], 1, Width);
            using Tensor output = new(new TensorShape(1, ValueDim), DType.F32);
            be.SsmGatedDeltaDecode(output, state, history, row, w, dt, a, nw, Kernel, KHeads, Sk, Hv, Sv, 1e-6f, 1f / MathF.Sqrt(Sk), 1e-6f, sigmoidGate);
            output.AsReadOnlySpan<float>().CopyTo(outs.AsSpan(s * ValueDim));
        }
        return (outs, state.AsReadOnlySpan<float>().ToArray(), history.AsReadOnlySpan<float>().ToArray());
    }

    private static void AssertClose(float[] want, float[] got, string what)
    {
        float scale = 0, worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: value {i} is {got[i]}");
            scale = MathF.Max(scale, MathF.Abs(want[i]));
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(worst <= Tolerance * scale, $"{what}: worst |diff| {worst:G4} over max {scale:G4} exceeds {Tolerance:G2} relative.");
    }

    private static float[] Fill(Random rng, int length, float scale)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 2 * scale;
        return values;
    }
}
