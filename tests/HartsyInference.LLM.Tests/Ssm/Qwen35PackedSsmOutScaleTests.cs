using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using Xunit;
using static HartsyInference.LLM.Tests.Ssm.SenseNovaLoopGgufTests;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The one case where the value-head untile and a per-tensor output scale touch the same tensor: a plain <c>qwen35</c> layer whose
/// <c>ssm_out</c> is packed NVFP4 with a <c>.scale</c> other than one and tiled value heads. The heads are narrower than an NVFP4 block, so the
/// untile widens the tensor to F16 and the scale must still reach the product, as it does on the F32 expansion of the same file. The CPU GEMM reads a weight's scale factor only for FP8
/// weights, so the load folds it into the widened values instead.</summary>
public sealed class Qwen35PackedSsmOutScaleTests
{
    private const int Hidden = 8, KeyHeads = 2, ValueHeads = 4, KeyDim = 4, ValueDim = 16, ConvKernel = 4;
    private const int Repeat = ValueHeads / KeyHeads, KeyWidth = KeyHeads * KeyDim, Cols = ValueHeads * ValueDim, Rows = 2;
    private const float Scale = 0.37f;

    [Fact]
    public void PackedSsmOutWithAScale_AfterTheUntile_GivesTheProductOfTheF32ExpansionTimesTheScale()
    {
        // A packed tensor of Rows x Cols values: one 64-value block per row, four UE4M3 block scales then 32 nibble bytes.
        Random random = new(5);
        Tensor packed = new(new TensorShape(Rows, Cols), DType.NVFP4);
        Span<byte> bytes = packed.AsSpan<byte>();
        random.NextBytes(bytes);
        for (int row = 0; row < Rows; row++)
            for (int i = 0; i < 4; i++) bytes[row * 36 + i] = (byte)random.Next(0x20, 0x50);

        // What the F32 expansion of the file holds: the decoded values, the value heads grouped, times the scale.
        using Tensor decoded = GgufDequantizer.Dequantize(packed, DType.F32);
        float[] grouped = TileColumns(decoded.AsReadOnlySpan<float>().ToArray(), Rows, ValueDim, KeyHeads, Repeat, inverse: true);
        float[] expected = grouped.Select(static v => (float)(Half)(v * Scale)).ToArray();

        Dictionary<string, Tensor> w = new()
        {
            ["blk.0.ssm_out.weight"] = packed,
            ["blk.0.ssm_out.scale"] = Vector([Scale]),
            ["blk.0.ssm_a"] = Vector(new float[ValueHeads]),
            ["blk.0.ssm_dt.bias"] = Vector(new float[ValueHeads]),
            ["blk.0.ssm_conv1d.weight"] = Matrix(new float[(2 * KeyWidth + ValueHeads * ValueDim) * ConvKernel], 2 * KeyWidth + ValueHeads * ValueDim, ConvKernel),
            ["blk.0.attn_qkv.weight"] = Matrix(new float[(2 * KeyWidth + ValueHeads * ValueDim) * Hidden], 2 * KeyWidth + ValueHeads * ValueDim, Hidden),
            ["blk.0.attn_gate.weight"] = Matrix(new float[ValueHeads * ValueDim * Hidden], ValueHeads * ValueDim, Hidden),
            ["blk.0.ssm_beta.weight"] = Matrix(new float[ValueHeads * Hidden], ValueHeads, Hidden),
            ["blk.0.ssm_alpha.weight"] = Matrix(new float[ValueHeads * Hidden], ValueHeads, Hidden),
        };
        Dictionary<string, Tensor> file = new(w);
        List<Tensor> owned = [];
        try
        {
            GgufOutputScales scales = GgufOutputScales.Fold(w, []);
            Qwen35Model.PreparePlainLinearAttention(w, file, 1, KeyHeads, ValueHeads, KeyDim, ValueDim, ConvKernel, owned);
            scales.ApplyToTensors(w, owned);
            scales.EnsureAllApplied();

            Tensor untiled = w["blk.0.ssm_out.weight"];
            Assert.NotEqual(DType.NVFP4, untiled.DType);
            Assert.Equal(1f, untiled.Fp8ScaleFactor);

            float[] input = SenseNovaLoopTests.Gaussian(new Random(9), 3 * Cols, 1f);
            using CpuBackend backend = new();
            using Tensor x = Matrix(input, 3, Cols);
            using Tensor y = new(new TensorShape(3, Rows), DType.F32);
            backend.Linear(y, x, untiled, null);

            float[] got = y.AsReadOnlySpan<float>().ToArray();
            for (int m = 0; m < 3; m++)
                for (int n = 0; n < Rows; n++)
                {
                    double want = 0;
                    for (int k = 0; k < Cols; k++) want += (double)input[m * Cols + k] * expected[n * Cols + k];
                    Assert.True(Math.Abs(want - got[m * Rows + n]) <= 1e-4 * Math.Max(1.0, Math.Abs(want)),
                        $"row {m}, output {n}: expected {want}, got {got[m * Rows + n]}");
                }
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
            foreach (Tensor t in file.Values) t.Dispose();
        }
    }
}
