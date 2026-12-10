using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>The CPU convolutions compute in F32 and read every operand through a <c>float*</c>. An operand of 16-bit elements must be
/// refused: read as floats it gives wrong values and runs past the end of its storage.</summary>
public sealed class CpuConvOperandDtypeTests
{
    public static TheoryData<string, string, string> Cases()
    {
        TheoryData<string, string, string> cases = [];
        foreach (string op in new[] { "Conv2D 1x1", "Conv2D 3x3", "Conv1d", "ConvTranspose1d", "ConvTranspose2d", "Conv3d", "Conv2dDepthwise" })
            foreach (string operand in new[] { "input", "weight", "bias" })
                foreach (string dtype in new[] { "BF16", "F16" })
                    cases.Add(op, operand, dtype);
        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void AnOperandOf16BitElementsIsRefused(string op, string operand, string dtype)
    {
        using CpuBackend backend = new();
        (Tensor input, Tensor weight, Tensor bias, TensorShape outputShape) = Operands(op);
        using Tensor expected = new(outputShape, DType.F32), actual = new(outputShape, DType.F32);
        Run(backend, op, expected, input, weight, bias);
        DType narrow = dtype == "BF16" ? DType.BF16 : DType.F16;
        using Tensor converted = (operand switch { "input" => input, "weight" => weight, _ => bias }).CastTo(narrow);

        Exception? refusal = Record.Exception(() => Run(backend, op, actual, operand == "input" ? converted : input,
            operand == "weight" ? converted : weight, operand == "bias" ? converted : bias));

        Assert.True(refusal is ArgumentException or NotSupportedException,
            refusal is null ? $"{op} took a {dtype} {operand} and returned values {RelativeError(expected, actual):F2} away from the F32 result."
                : $"{op} failed with {refusal.GetType().Name}: {refusal.Message}");
        Assert.Contains("F32", refusal!.Message, StringComparison.Ordinal);
        foreach (Tensor tensor in new[] { input, weight, bias }) tensor.Dispose();
    }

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
