using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Gemm;

/// <summary>Batched CPU projections keep the same reduction order as independent one-row calls.</summary>
public sealed class CpuLinearRowTests
{
    [Theory]
    [InlineData(1, 32, 4, false)]
    [InlineData(2, 32, 4, true)]
    [InlineData(7, 96, 12, true)]
    [InlineData(31, 224, 28, false)]
    [InlineData(32, 256, 32, true)]
    [InlineData(33, 288, 36, false)]
    [InlineData(65, 512, 64, true)]
    [InlineData(67, 768, 100, true)]
    [InlineData(64, 1024, 128, false)]
    [InlineData(50, 255, 36, true)]
    [InlineData(32, 257, 32, true)]
    [InlineData(39, 256, 35, true)]
    public void BatchedProjectionMatchesOneRowAtATime(int rows, int inputs, int outputs, bool withBias)
    {
        using CpuBackend backend = new();
        using Tensor data = new(new TensorShape(rows, inputs), DType.F32);
        using Tensor weight = new(new TensorShape(outputs, inputs), DType.F32);
        using Tensor? bias = withBias ? new Tensor(new TensorShape(outputs), DType.F32) : null;
        using Tensor expected = new(new TensorShape(rows, outputs), DType.F32);
        using Tensor actual = new(expected.Shape, DType.F32);
        Random random = new(8741);
        Fill(data);
        Fill(weight);
        if (bias is not null) Fill(bias);
        actual.AsSpan<float>().Fill(float.NaN);
        for (int row = 0; row < rows; row++)
        {
            using Tensor input = data.SliceRows(row, 1);
            using Tensor output = expected.SliceRows(row, 1);
            backend.Linear(output, input, weight, bias);
        }

        backend.Linear(actual, data, weight, bias);
        Assert.True(MemoryMarshal.AsBytes(expected.AsReadOnlySpan<float>()).SequenceEqual(
            MemoryMarshal.AsBytes(actual.AsReadOnlySpan<float>())));

        void Fill(Tensor tensor)
        {
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = random.NextSingle() - 0.5f;
            }
        }
    }
}
