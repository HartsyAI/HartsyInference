using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.OpParity.Cases;

/// <summary>The Qwen4 device ops with a composed default: the gated residual read and write (<see cref="IBackend.HcGatedRead"/>, one case per
/// row-count route of the CUDA read: the fused decode kernels up to eight rows, the many-row read above) and the Gated DeltaNet decode step
/// (<see cref="IBackend.SsmGatedDeltaStep"/>, both output gates). Judged against the CPU backend, which runs the composed ops. The n-gram step
/// (<see cref="IBackend.NgramGateConvStep"/>) has no composed default or backend-level host form, so its case set is not here: the CUDA step
/// is compared with the host layer by <c>Qwen4CachedDecodeCudaTests</c>.</summary>
public static class GatedStateCases
{
    public const string Family = "gatedstate";

    private static readonly string[] CpuAndCuda = ["cpu", "cuda"];

    private static readonly Acceptance Composed = Acceptance.AgainstHost(2e-4, 1e-3,
        "the device kernels sum in a block order and use the device's sigmoid, where the CPU backend runs the composed ops one by one");

    public static IReadOnlyList<OpCase> Cases() =>
    [
        Read("hc_gated_read_1row_inject", 1, true), Read("hc_gated_read_8rows_inject", 8, true), Read("hc_gated_read_13rows_inject", 13, true),
        Read("hc_gated_read_8rows_noinject", 8, false), Read("hc_gated_read_13rows_noinject", 13, false),
        Write("hc_gated_write_1row", 1), Write("hc_gated_write_13rows", 13),
        Step("ssm_gated_delta_step_sigmoid_tiny", true, 2, 4, 16, 16, 4), Step("ssm_gated_delta_step_silu_tiny", false, 2, 4, 16, 16, 3),
        Step("ssm_gated_delta_step_sigmoid_qwen4", true, 16, 32, 128, 128, 4),
    ];

    private static bool Serves(IBackend be) => be.Device.IsCpu || be.Device.IsCuda;

    private const int Groups = 4, Width = 32, Rank = 8;

    private static OpCase Read(string name, int rows, bool inject) => new(Family, name, seed =>
        {
            int d = Groups * Width;
            OpTensors t = new();
            t.Inputs["x"] = Seeded.F32(new TensorShape(rows, Groups, Width), seed, 1, 2f);
            t.Inputs["normScale"] = Seeded.F32(new TensorShape(d), seed, 2, 0.5f);
            t.Inputs["down"] = Seeded.F32(new TensorShape(Rank, d), seed, 3, 0.2f);
            t.Inputs["up"] = Seeded.F32(new TensorShape(d, Rank), seed, 4, 0.5f);
            if (inject)
            {
                t.Inputs["injectWeight"] = Seeded.F32(new TensorShape(Groups, d), seed, 5, 0.2f);
                t.Outputs["inject"] = Seeded.Zeros(new TensorShape(rows, Groups));
            }
            t.Outputs["mixed"] = Seeded.Zeros(new TensorShape(rows, Width));
            return t;
        },
        (be, t) => be.HcGatedRead(t.Outputs["mixed"], t.Outputs.GetValueOrDefault("inject"), t.Inputs["x"], t.Inputs["normScale"], t.Inputs["down"],
            t.Inputs["up"], t.Inputs.GetValueOrDefault("injectWeight"), 1e-6f), Serves, CpuAndCuda, Composed);

    private static OpCase Write(string name, int rows) => new(Family, name, seed =>
        {
            OpTensors t = new();
            t.Inputs["residual"] = Seeded.F32(new TensorShape(rows, Groups, Width), seed, 1, 2f);
            t.Inputs["sub"] = Seeded.F32(new TensorShape(rows, Width), seed, 2, 2f);
            t.Inputs["inject"] = Seeded.F32(new TensorShape(rows, Groups), seed, 3, 1f);
            t.Outputs["out"] = Seeded.Zeros(new TensorShape(rows, Groups, Width));
            return t;
        },
        (be, t) => be.HcGatedWrite(t.Outputs["out"], t.Inputs["residual"], t.Inputs["sub"], t.Inputs["inject"]), Serves, CpuAndCuda, Composed);

    /// <summary>One decode step from a seeded carried state; the output, the state and the conv history are all outputs.</summary>
    private static OpCase Step(string name, bool sigmoidGate, int kHeads, int hv, int sv, int sk, int kernel) => new(Family, name, seed =>
        {
            int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
            OpTensors t = new();
            t.Inputs["qk"] = Seeded.F32(new TensorShape(1, 2 * keyDim), seed, 1, 2f);
            t.Inputs["v"] = Seeded.F32(new TensorShape(1, valueDim), seed, 2, 2f);
            t.Inputs["z"] = Seeded.F32(new TensorShape(1, valueDim), seed, 3, 3f);
            t.Inputs["alpha"] = Seeded.F32(new TensorShape(1, hv), seed, 4, 2f);
            t.Inputs["beta"] = Seeded.F32(new TensorShape(1, hv), seed, 5, 3f);
            t.Inputs["convW"] = Seeded.F32(new TensorShape(convDim, kernel), seed, 6, 0.5f);
            t.Inputs["dtBias"] = Seeded.F32(new TensorShape(hv), seed, 7, 1f);
            t.Inputs["ssmA"] = Negative(Seeded.F32(new TensorShape(hv), seed, 8, 1f));
            t.Inputs["normW"] = Positive(Seeded.F32(new TensorShape(sv), seed, 9, 0.5f));
            t.Outputs["state"] = Seeded.F32(new TensorShape(hv, sv, sk), seed, 10, 0.1f);
            t.Outputs["history"] = Seeded.F32(new TensorShape(kernel - 1, convDim), seed, 11, 1f);
            t.Outputs["out"] = Seeded.Zeros(new TensorShape(1, valueDim));
            return t;
        },
        (be, t) => be.SsmGatedDeltaStep(t.Outputs["out"], t.Outputs["state"], t.Outputs["history"], t.Inputs["qk"], t.Inputs["v"], t.Inputs["z"],
            t.Inputs["alpha"], t.Inputs["beta"], t.Inputs["convW"], t.Inputs["dtBias"], t.Inputs["ssmA"], t.Inputs["normW"], kernel, kHeads, sk,
            hv, sv,
            1e-6f, 1f / MathF.Sqrt(sk), 1e-6f, sigmoidGate), Serves, CpuAndCuda, Composed);

    /// <summary>Maps a seeded value in [-1, 1] to [-1.5, -0.1], the decay rates' range.</summary>
    private static Tensor Negative(Tensor t)
    {
        foreach (ref float v in t.AsSpan<float>()) v = -0.8f + 0.7f * v;
        return t;
    }

    /// <summary>Maps a seeded value in [-0.5, 0.5] to [0.5, 1.5], a norm gain's range.</summary>
    private static Tensor Positive(Tensor t)
    {
        foreach (ref float v in t.AsSpan<float>()) v += 1f;
        return t;
    }
}
