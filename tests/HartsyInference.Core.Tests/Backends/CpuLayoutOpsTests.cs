using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The CPU transpose, head permute and broadcast add over two batches, each element against where its definition puts it.</summary>
public sealed class CpuLayoutOpsTests
{
    [Fact]
    public void Transpose2D_SwapsTheAxesOfEachBatch()
    {
        const int Batch = 2, Rows = 3, Columns = 5;
        using Tensor input = Counting(new TensorShape(Batch, Rows, Columns)), output = new(new TensorShape(Batch, Columns, Rows), DType.F32);
        using CpuBackend backend = new();

        backend.Transpose2D(output, input, Rows, Columns);

        for (int i = 0; i < output.ElementCount; i++)
        {
            int batch = i / (Rows * Columns), column = i / Rows % Columns, row = i % Rows;
            Assert.Equal((batch * Rows + row) * Columns + column, output.AsReadOnlySpan<float>()[i]);
        }
    }

    [Fact]
    public void Permute0213_SwapsTheMiddleAxes()
    {
        const int Batch = 2, Sequence = 3, Heads = 4, Width = 5;
        using Tensor input = Counting(new TensorShape(Batch, Sequence, Heads, Width)), output = new(new TensorShape(Batch, Heads, Sequence, Width), DType.F32);
        using CpuBackend backend = new();

        backend.Permute0213(output, input, Sequence, Heads, Width);

        for (int i = 0; i < output.ElementCount; i++)
        {
            int d = i % Width, s = i / Width % Sequence, h = i / (Width * Sequence) % Heads, b = i / (Width * Sequence * Heads);
            Assert.Equal(((b * Sequence + s) * Heads + h) * Width + d, output.AsReadOnlySpan<float>()[i]);
        }
    }

    [Fact]
    public void BroadcastAdd_AddsEachBatchsOwnChannelBias()
    {
        const int Batch = 2, Channels = 3, Spatial = 4;
        using Tensor hidden = Counting(new TensorShape(Batch, Channels, Spatial)), bias = new(new TensorShape(Batch, Channels), DType.F32);
        for (int i = 0; i < bias.ElementCount; i++) bias.AsSpan<float>()[i] = 100f * (i + 1);
        using CpuBackend backend = new();

        backend.BroadcastAdd(hidden, bias, Channels, Spatial);

        for (int i = 0; i < hidden.ElementCount; i++) Assert.Equal(i + 100f * (i / Spatial + 1), hidden.AsReadOnlySpan<float>()[i]);
    }

    private static Tensor Counting(TensorShape shape)
    {
        Tensor tensor = new(shape, DType.F32);
        for (int i = 0; i < tensor.ElementCount; i++) tensor.AsSpan<float>()[i] = i;
        return tensor;
    }
}
