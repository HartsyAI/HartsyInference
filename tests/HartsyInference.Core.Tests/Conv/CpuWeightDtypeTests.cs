using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>The CPU convolutions and norms compute in F32 and read every operand through a <c>float*</c>. A weight or bias of 16-bit
/// elements is converted once and kept beside the stored one; a 16-bit input is refused, because reading it as floats gives wrong
/// values and runs past the end of its storage.</summary>
public sealed class CpuWeightDtypeTests
{
    private static readonly string[] Ops =
        ["Conv2D 1x1", "Conv2D 3x3", "Conv1d", "ConvTranspose1d", "ConvTranspose2d", "Conv3d", "Conv2dDepthwise", "GroupNorm", "LayerNorm", "RmsNorm", "Snake", "Prelu"];

    public static TheoryData<string, string, string> WeightCases() => Cases("weight", "bias");

    public static TheoryData<string, string, string> InputCases() => Cases("input", "output");

    private static TheoryData<string, string, string> Cases(params string[] operands)
    {
        TheoryData<string, string, string> cases = [];
        foreach (string op in Ops)
            foreach (string operand in operands)
                foreach (string dtype in new[] { "BF16", "F16" })
                {
                    if ((op is "RmsNorm" or "Prelu") && operand == "bias") continue;                             // they have none
                    if (op == "Conv2dDepthwise" && operand == "output" && dtype == "BF16") continue;          // the host kernel writes BF16
                    cases.Add(op, operand, dtype);
                }
        return cases;
    }

    [Theory]
    [MemberData(nameof(WeightCases))]
    public void A16BitWeightGivesTheResultOfItsF32Copy(string op, string operand, string dtype)
    {
        using CpuBackend backend = new();
        (Tensor input, Tensor weight, Tensor bias, TensorShape outputShape) = Operands(op);
        using Tensor heldInput = input, heldWeight = weight, heldBias = bias;
        using Tensor expected = new(outputShape, DType.F32), actual = new(outputShape, DType.F32);
        using Tensor stored = (operand == "weight" ? weight : bias).CastTo(Narrow(dtype));
        using Tensor widened = stored.CastTo(DType.F32);
        Run(backend, op, expected, input, operand == "weight" ? widened : weight, operand == "bias" ? widened : bias);

        Run(backend, op, actual, input, operand == "weight" ? stored : weight, operand == "bias" ? stored : bias);

        Assert.True(expected.AsReadOnlySpan<float>().SequenceEqual(actual.AsReadOnlySpan<float>()),
            $"{op} with a {dtype} {operand} is {RelativeError(expected, actual):E2} away from the F32 result.");
    }

    [Theory]
    [MemberData(nameof(InputCases))]
    public void AnInputOrOutputOf16BitElementsIsRefused(string op, string operand, string dtype)
    {
        using CpuBackend backend = new();
        (Tensor input, Tensor weight, Tensor bias, TensorShape outputShape) = Operands(op);
        using Tensor wideInput = input, heldWeight = weight, heldBias = bias;
        using Tensor output = new(outputShape, operand == "output" ? Narrow(dtype) : DType.F32);
        using Tensor narrow = input.CastTo(Narrow(dtype));

        Exception? refusal = Record.Exception(() => Run(backend, op, output, operand == "input" ? narrow : input, weight, bias));

        Assert.True(refusal is ArgumentException or NotSupportedException, $"{op} took a {dtype} {operand}: {refusal?.Message ?? "no error"}");
        Assert.Contains("F32", refusal!.Message, StringComparison.Ordinal);
    }

    /// <summary>A 16-bit output is half the size the kernel writes, so taking one overwrites whatever lies behind it.</summary>
    [Theory]
    [InlineData("Add")]
    [InlineData("Mul")]
    [InlineData("Scale")]
    [InlineData("Clamp")]
    [InlineData("Gelu")]
    [InlineData("Silu")]
    [InlineData("Sigmoid")]
    [InlineData("Tanh")]
    [InlineData("LeakyRelu")]
    [InlineData("Elu")]
    [InlineData("Concat")]
    [InlineData("Transpose2D")]
    [InlineData("Permute0213")]
    [InlineData("BroadcastAdd")]
    public void AnActivationOf16BitElementsIsRefused(string op)
    {
        using CpuBackend backend = new();
        using Tensor f32 = Random(1, 1, 4, 4, 4), other = Random(2, 1, 4, 4, 4), narrow = f32.CastTo(DType.F16);

        Assert.Throws<ArgumentException>(() => Run(narrow, f32));
        Assert.Throws<ArgumentException>(() => Run(f32, narrow));

        void Run(Tensor output, Tensor input)
        {
            switch (op)
            {
                case "Add": backend.Add(output, input, other); break;
                case "Mul": backend.Mul(output, input, other); break;
                case "Scale": backend.Scale(output, input, 2); break;
                case "Clamp": backend.Clamp(output, input, 0, 1); break;
                case "Gelu": backend.Gelu(output, input); break;
                case "Silu": backend.Silu(output, input); break;
                case "Sigmoid": backend.Sigmoid(output, input); break;
                case "Tanh": backend.Tanh(output, input); break;
                case "LeakyRelu": backend.LeakyRelu(output, input, 0.2f); break;
                case "Elu": backend.Elu(output, input, 1); break;
                case "Concat": backend.Concat(output, [input], 0); break;
                case "Transpose2D": backend.Transpose2D(output, input, 4, 4); break;
                case "Permute0213": backend.Permute0213(output, input, 4, 4, 4); break;
                case "BroadcastAdd": backend.BroadcastAdd(output, input, 4, 16); break;
            }
        }
    }

    /// <summary>The remaining host kernels: each reads or writes one of these operands as floats.</summary>
    [Theory]
    [InlineData("BatchedMatMul")]
    [InlineData("Attention")]
    [InlineData("AdaInstanceNorm1d")]
    [InlineData("Stft")]
    [InlineData("Prelu")]
    [InlineData("Fill")]
    [InlineData("CastToF16")]
    [InlineData("CastToF32")]
    [InlineData("ChwF32ToHwcU8")]
    [InlineData("QkvSplitNorm")]
    [InlineData("QkvSplitNormHeadMajor")]
    [InlineData("ReadResidentInto")]
    public void TheOtherHostKernelsRefuse16BitOperands(string op)
    {
        using CpuBackend cpu = new();
        IBackend backend = cpu;
        using Tensor x = Random(1, 1, 4, 4, 4), y = Random(2, 1, 4, 4, 4), narrow = x.CastTo(DType.BF16), weight = Random(3, 4);
        using Tensor seq = Random(1, 1, 4, 16), seqOut = new(seq.Shape, DType.F32), narrowSeq = seq.CastTo(DType.BF16);
        using Tensor packed = Random(1, 1, 4, 24), gamma = Random(2, 1, 4);
        using Tensor q = new(new TensorShape([1L, 4, 8]), DType.F32), k = new(q.Shape, DType.F32), v = new(q.Shape, DType.BF16);
        using Tensor heads = new(new TensorShape([1L, 2, 4, 4]), DType.F32), narrowHeads = new(heads.Shape, DType.BF16);

        Exception? refusal = Record.Exception(() =>
        {
            switch (op)
            {
                case "BatchedMatMul": backend.BatchedMatMul(seqOut, narrowSeq, seq); break;
                case "Attention": backend.ScaledDotProductAttention(x, y, narrow, y, null, 1); break;
                case "AdaInstanceNorm1d": backend.AdaInstanceNorm1d(seqOut, narrowSeq, gamma, gamma, 1e-5f); break;
                case "Stft": backend.Stft(x, narrowSeq, 4, 4, weight); break;
                case "ReadResidentInto": backend.ReadResidentInto(narrow, new float[32]); break;
                case "Prelu": backend.Prelu(seqOut, narrowSeq, weight); break;
                case "Fill": backend.Fill(narrow, 1); break;
                case "CastToF16": backend.CastToF16(x, narrow); break;
                case "CastToF32": backend.CastToF32(narrow, x); break;
                case "ChwF32ToHwcU8": backend.ChwF32ToHwcU8(new Tensor(new TensorShape([1L, 4, 4, 3]), DType.U8), narrow); break;
                case "QkvSplitNorm": backend.QkvSplitNorm(q, k, v, packed, weight, weight, 1e-6f); break;
                case "QkvSplitNormHeadMajor": backend.QkvSplitNormHeadMajor(heads, heads, narrowHeads, packed, weight, weight, 1e-6f); break;
            }
        });

        Assert.True(refusal is ArgumentException or NotSupportedException, $"{op}: {refusal?.ToString() ?? "no error"}");
        Assert.Contains("F32", refusal!.Message, StringComparison.Ordinal);
    }

    /// <summary>The fused QKV split norms its rows with stored weights, which may be 16-bit.</summary>
    [Fact]
    public void TheFusedQkvSplitTakes16BitNormWeights()
    {
        using CpuBackend backend = new();
        using Tensor packed = Random(1, 1, 4, 24), stored = Random(2, 4).CastTo(DType.BF16), widened = stored.CastTo(DType.F32);
        float[] expected = Split(widened), actual = Split(stored);
        Assert.Equal(expected, actual);

        float[] Split(Tensor weight)
        {
            using Tensor q = new(new TensorShape([1L, 4, 8]), DType.F32), k = new(q.Shape, DType.F32), v = new(q.Shape, DType.F32);
            ((IBackend)backend).QkvSplitNorm(q, k, v, packed, weight, weight, 1e-6f);
            return [.. q.AsReadOnlySpan<float>(), .. k.AsReadOnlySpan<float>(), .. v.AsReadOnlySpan<float>()];
        }
    }

    [Fact]
    public void AWeightIsConvertedOnceAndItsCopyDiesWithIt()
    {
        using Tensor f32 = Random(1, 4, 4);
        Tensor stored = f32.CastTo(DType.BF16);

        Tensor copy = CpuF32Weights.Of(stored);

        Assert.Equal(DType.F32, copy.DType);
        Assert.Same(copy, CpuF32Weights.Of(stored));
        Assert.Same(f32, CpuF32Weights.Of(f32));
        stored.Dispose();
        Assert.Throws<ObjectDisposedException>(() => copy.AsSpan<float>().Length);
    }

    private static DType Narrow(string dtype) => dtype == "BF16" ? DType.BF16 : DType.F16;

    /// <summary>The padded frames of a causal 3D convolution are built through the same kind of pointer.</summary>
    [Theory]
    [InlineData("padded")]
    [InlineData("input")]
    [InlineData("cache")]
    public void PaddedFramesOf16BitElementsAreRefused(string operand)
    {
        using CpuBackend backend = new();
        using Tensor input = Random(1, 1, 2, 2, 4, 4), cache = Random(2, 1, 2, 1, 4, 4), padded = new(new TensorShape([3L, 2, 4, 4]), DType.F32);
        using Tensor converted = (operand switch { "padded" => padded, "input" => input, _ => cache }).CastTo(DType.BF16);

        Assert.Throws<ArgumentException>(() => ((IBackend)backend).BuildPaddedFrames(operand == "padded" ? converted : padded,
            operand == "input" ? converted : input, operand == "cache" ? converted : cache, zeroPad: 0));
    }

    private static (Tensor Input, Tensor Weight, Tensor Bias, TensorShape Output) Operands(string op) => op switch
    {
        "Conv2D 1x1" => (Random(1, 1, 4, 6, 6), Random(2, 5, 4, 1, 1), Random(3, 5), new TensorShape([1L, 5, 6, 6])),
        "Conv2D 3x3" => (Random(1, 1, 4, 6, 6), Random(2, 5, 4, 3, 3), Random(3, 5), new TensorShape([1L, 5, 6, 6])),
        "Conv1d" => (Random(1, 1, 4, 12), Random(2, 5, 4, 3), Random(3, 5), new TensorShape([1L, 5, 12])),
        "ConvTranspose1d" => (Random(1, 1, 4, 6), Random(2, 4, 5, 4), Random(3, 5), new TensorShape([1L, 5, 14])),
        "ConvTranspose2d" => (Random(1, 1, 4, 5, 5), Random(2, 4, 5, 2, 2), Random(3, 5), new TensorShape([1L, 5, 10, 10])),
        "Conv3d" => (Random(1, 1, 4, 3, 5, 5), Random(2, 5, 4, 3, 3, 3), Random(3, 5), new TensorShape([1L, 5, 3, 5, 5])),
        "GroupNorm" => (Random(1, 1, 4, 6, 6), Random(2, 4), Random(3, 4), new TensorShape([1L, 4, 6, 6])),
        "Snake" or "Prelu" => (Random(1, 1, 4, 12), Random(2, 4), Random(3, 4), new TensorShape([1L, 4, 12])),
        "LayerNorm" or "RmsNorm" => (Random(1, 1, 3, 11), Random(2, 11), Random(3, 11), new TensorShape([1L, 3, 11])),
        "Conv2dDepthwise" => (Random(1, 1, 4, 6, 6), Random(2, 4, 1, 3, 3), Random(3, 4), new TensorShape([1L, 4, 6, 6])),
        _ => throw new ArgumentOutOfRangeException(nameof(op), op, null),
    };

    private static void Run(IBackend backend, string op, Tensor output, Tensor input, Tensor weight, Tensor bias)
    {
        switch (op)
        {
            case "Conv2D 1x1": backend.Conv2D(output, input, weight, bias, 1, 1, 0, 0); break;
            case "Conv2D 3x3": backend.Conv2D(output, input, weight, bias, 1, 1, 1, 1); break;
            case "Conv1d": backend.Conv1d(output, input, weight, bias, 1, 1, 1, 1, 1); break;
            case "ConvTranspose1d": backend.ConvTranspose1d(output, input, weight, bias, 2, 0, 0, 1, 1); break;
            case "ConvTranspose2d": backend.ConvTranspose2d(output, input, weight, bias, 2, 2, 0, 0); break;
            case "Conv3d": backend.Conv3d(output, input, weight, bias, 1, 1, 1, 1, 1, 1); break;
            case "GroupNorm": backend.GroupNorm(output, input, weight, bias, 2, 1e-5f); break;
            case "LayerNorm": backend.LayerNorm(output, input, weight, bias, 1e-5f); break;
            case "RmsNorm": backend.RmsNorm(output, input, weight, 1e-5f); break;
            case "Snake": backend.Snake(output, input, weight, bias); break;
            case "Prelu": backend.Prelu(output, input, weight); break;
            case "Conv2dDepthwise": backend.Conv2dDepthwise(output, input, weight, bias, 1, 1, 1, 1); break;
        }
    }

    private static Tensor Random(int seed, params long[] dims)
    {
        Random random = new(seed);
        Tensor tensor = new(new TensorShape(dims), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }

    private static double RelativeError(Tensor expected, Tensor actual)
    {
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        double error = 0, power = 0;
        for (int i = 0; i < e.Length; i++)
        {
            error += ((double)a[i] - e[i]) * ((double)a[i] - e[i]);
            power += (double)e[i] * e[i];
        }
        return Math.Sqrt(error / power);
    }
}
