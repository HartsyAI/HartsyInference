using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The CPU ops on tensors of more than 2³¹ elements, whose end 32-bit counts and offsets cannot reach: the op must give the last chunk what it gives the same
/// values in a small tensor. <see cref="RepeatedMemory"/> makes such a tensor out of two chunks, but the ops still walk all of it, a quarter of an hour in all, so the tests
/// run only with <c>HARTSY_LARGE_TENSOR_TESTS=1</c>: <c>dotnet test --filter FullyQualifiedName~CpuLargeTensor</c>. Windows only.</summary>
[Trait("Category", "Slow")]
public sealed unsafe class CpuLargeTensorTests
{
    // 129 chunks of 2²⁴ elements: 2³¹ + 2²⁴.
    private const int Chunks = 129, Rows = 4096, Columns = 4096, Chunk = Rows * Columns, Channels = 2, Time = Chunk / Channels;

    public static TheoryData<string> Ops =>
    [
        "Add", "Mul", "Scale", "Clamp", "Gelu", "Silu", "Sigmoid", "Tanh", "LeakyRelu", "Elu", "Snake", "Transpose2D", "Permute0213", "Conv1d", "ConvTranspose1d",
        "CastToF16", "CastToBf16", "CastF16ToF32", "CastBf16ToF32",
    ];

    [LargeTensorTheory]
    [MemberData(nameof(Ops))]
    public void TheLastChunk_GetsWhatASmallTensorGets(string op)
    {
        DType from = op switch { "CastF16ToF32" => DType.F16, "CastBf16ToF32" => DType.BF16, _ => DType.F32 };
        DType to = op switch { "CastToF16" => DType.F16, "CastToBf16" => DType.BF16, _ => DType.F32 };
        using Tensor values = Values().CastTo(from), expected = new(new TensorShape(1, Channels, Time), to);
        using RepeatedMemory input = new(Chunks, Chunk * (long)values.DType.ComputeByteCount(1)), output = new(Chunks, Chunk * (long)to.ComputeByteCount(1));
        long inputBytes = from.ComputeByteCount(Chunk), outputBytes = to.ComputeByteCount(Chunk);
        Buffer.MemoryCopy(values.DataPointer, input.Last, inputBytes, inputBytes);
        using CpuBackend backend = new();
        Run(backend, op, expected, values);

        using Tensor wholeInput = new(input.Pointer, new TensorShape(Chunks, Channels, Time), from), wholeOutput = new(output.Pointer, new TensorShape(Chunks, Channels, Time), to);
        Run(backend, op, wholeOutput, wholeInput);

        Assert.True(new ReadOnlySpan<byte>(expected.DataPointer, (int)outputBytes).SequenceEqual(new ReadOnlySpan<byte>(output.Last, (int)outputBytes)), $"{op} did not fill the last chunk");
    }

    [LargeTensorFact]
    public void BroadcastAdd_ReachesTheLastChannel()
    {
        using RepeatedMemory memory = new(Chunks, Chunk * (long)sizeof(float));
        using Tensor hidden = new(memory.Pointer, new TensorShape(1, Chunks, Chunk), DType.F32), bias = new(new TensorShape(1, Chunks), DType.F32);
        bias.AsSpan<float>()[^1] = 3f;
        using CpuBackend backend = new();

        backend.BroadcastAdd(hidden, bias, Chunks, Chunk);

        Assert.Equal(3f, ((float*)memory.Last)[0]);
        Assert.Equal(3f, ((float*)memory.Last)[Chunk - 1]);
    }

    /// <summary>A 3×3 convolution over 64 channels of a 2048×2048 map makes such a matrix. With 32-bit offsets this ended the process with an access violation.</summary>
    [LargeTensorFact]
    public void MatMul_ReadsTheLastRow()
    {
        const int RowLength = 32768, RowsPerChunk = Chunk / RowLength, K = Chunks * RowsPerChunk;
        using RepeatedMemory memory = new(Chunks, Chunk * (long)sizeof(float));
        using Tensor a = new(new TensorShape(1, K), DType.F32), b = new(memory.Pointer, new TensorShape(K, RowLength), DType.F32), output = new(new TensorShape(1, RowLength), DType.F32);
        a.AsSpan<float>().Fill(2f);
        float* last = (float*)memory.Last + (RowsPerChunk - 1) * RowLength;
        for (int j = 0; j < RowLength; j++) last[j] = j;
        using CpuBackend backend = new();

        backend.MatMul(output, a, b);

        ReadOnlySpan<float> row = output.AsReadOnlySpan<float>();
        for (int j = 0; j < RowLength; j++) Assert.Equal(2f * j, row[j]);
    }

    private static void Run(IBackend backend, string op, Tensor output, Tensor input)
    {
        using Tensor perChannel = Filled(new TensorShape(Channels), 0.5f), kernel = Filled(new TensorShape(Channels, Channels, 1), 0.25f);
        switch (op)
        {
            case "Add": backend.Add(output, input, input); break;
            case "Mul": backend.Mul(output, input, input); break;
            case "Scale": backend.Scale(output, input, 1.5f); break;
            case "Clamp": backend.Clamp(output, input, -0.5f, 0.5f); break;
            case "Gelu": backend.Gelu(output, input); break;
            case "Silu": backend.Silu(output, input); break;
            case "Sigmoid": backend.Sigmoid(output, input); break;
            case "Tanh": backend.Tanh(output, input); break;
            case "LeakyRelu": backend.LeakyRelu(output, input, 0.2f); break;
            case "Elu": backend.Elu(output, input, 1f); break;
            case "Snake": backend.Snake(output, input, perChannel, null); break;
            case "Transpose2D": backend.Transpose2D(output, input, Rows, Columns); break;
            case "Permute0213": backend.Permute0213(output, input, Rows, 64, Columns / 64); break;
            case "Conv1d": backend.Conv1d(output, input, kernel, null, 1, 0, 0, 1, 1); break;
            case "ConvTranspose1d": backend.ConvTranspose1d(output, input, kernel, null, 1, 0, 0, 1, 1); break;
            case "CastToF16": backend.CastToF16(output, input); break;
            case "CastToBf16": backend.CastToBf16(output, input); break;
            case "CastF16ToF32" or "CastBf16ToF32": backend.CastToF32(output, input); break;
            default: throw new ArgumentException($"No such op: {op}.", nameof(op));
        }
    }

    // Never zero, so a chunk the op left untouched cannot look right.
    private static Tensor Values()
    {
        Tensor tensor = new(new TensorShape(1, Channels, Time), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 1021 - 510.5f) / 256f;
        return tensor;
    }

    private static Tensor Filled(TensorShape shape, float value)
    {
        Tensor tensor = new(shape, DType.F32);
        tensor.AsSpan<float>().Fill(value);
        return tensor;
    }

    private static string? SkipReason => !OperatingSystem.IsWindows() ? "SKIPPED: the repeated mapping is written for Windows only."
        : Environment.GetEnvironmentVariable("HARTSY_LARGE_TENSOR_TESTS") != "1" ? "SKIPPED: takes a quarter of an hour; set HARTSY_LARGE_TENSOR_TESTS=1 to run it." : null;

    private sealed class LargeTensorFactAttribute : FactAttribute
    {
        public LargeTensorFactAttribute() => Skip = SkipReason;
    }

    private sealed class LargeTensorTheoryAttribute : TheoryAttribute
    {
        public LargeTensorTheoryAttribute() => Skip = SkipReason;
    }
}
