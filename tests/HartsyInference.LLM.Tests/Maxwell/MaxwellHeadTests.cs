using System.Reflection;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Maxwell;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Maxwell;

public sealed class MaxwellHeadTests
{
    [Fact]
    public void ProductionCpuHeadWidensAtMost64MiBPerCall()
    {
        const int vocab = 200704, width = 2048;
        Assert.Equal(8192, MaxwellModel.CpuHeadChunkRows(vocab, width));
        Assert.Equal((64L << 20) + (8192 + width + vocab) * sizeof(float),
            MaxwellModel.CpuProjectionBytes(vocab, width, 1, DType.BF16, 8192));
        Assert.Equal(8192, MaxwellModel.CpuHeadChunkRows(8192, width));
        Assert.Equal(1_645_780_992, MaxwellModel.GenerationProjectionBytes(vocab, width, 1, DType.F8E4M3, plain: false));
        // Even just over the threshold the managed result can coexist with the tile without raising the peak.
        foreach (int rows in new[] { 1, width, 16384 })
        {
            const int small = 8193;
            long result = (long)small * rows * sizeof(float);
            long cast = (long)small * width * sizeof(float);
            long peak = MaxwellModel.CpuProjectionBytes(small, width, rows, DType.BF16, MaxwellModel.CpuHeadChunkRows(small, width));
            Assert.True(peak <= (long)rows * width * sizeof(float) + result + Math.Max(cast, result));
        }
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(false, 1)]
    [InlineData(true, 35)]
    [InlineData(false, 35)]
    public void HalfPrecisionChunksMatchWholeCpuProjectionBitForBit(bool bf16, int rows)
    {
        const int vocab = 73, width = 67;
        using CpuBackend cpu = new();
        using Tensor source = new(new TensorShape(vocab, width), DType.F32);
        Fill(source.AsSpan<float>());
        using Tensor weight = source.CastTo(bf16 ? DType.BF16 : DType.F16);
        float[] hidden = new float[rows * width];
        Fill(hidden);
        float[] expected = HostOps.Project(cpu, hidden, rows, width, weight, vocab);
        float[] actual = MaxwellModel.ProjectHead(cpu, weight, hidden, rows, chunkRows: 35);
        Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));

        static void Fill(Span<float> data)
        {
            for (int i = 0; i < data.Length; i++) data[i] = MathF.Sin(i * 1.7f);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryTileReleasesItsViewsAndOutputEvenWhenTheSecondCallFails(bool fail)
    {
        using CpuBackend cpu = new();
        IBackend backend = DispatchProxy.Create<IBackend, Recorder>();
        Recorder recorder = (Recorder)backend;
        recorder.Cpu = cpu;
        recorder.FailSecond = fail;
        using Tensor weight = new(new TensorShape(7, 3), DType.BF16);
        weight.AsSpan<ushort>().Fill(0x3f80);
        float[] Run() => MaxwellModel.ProjectHead(backend, weight, [1, 2, 3], 1, chunkRows: 3);

        if (fail) Assert.Throws<OutOfMemoryException>(() => Run());
        else Assert.Equal(Enumerable.Repeat(6f, 7), Run());
        Assert.Equal(fail ? new long[] { 3, 3 } : new long[] { 3, 3, 1 }, recorder.Weights.Select(t => t.Shape[0]));
        Assert.All(recorder.Weights.Concat(recorder.Outputs).Append(recorder.Input!), AssertDisposed);
        Assert.Equal((ushort)0x3f80, weight.AsReadOnlySpan<ushort>()[0]);
    }

    [Fact]
    public void DevicePackedAndModifiedHeadsReachTheBackendIntact()
    {
        IBackend backend = DispatchProxy.Create<IBackend, Recorder>();
        Recorder recorder = (Recorder)backend;
        using Tensor half = new(new TensorShape(7, 3), DType.F16);
        using Tensor packed = new(half.Shape, DType.F8E4M3);
        using Tensor full = new(half.Shape, DType.F32);
        recorder.Device = DeviceKind.Cuda();
        Whole(half);
        recorder.Device = DeviceKind.Cpu;
        Whole(packed);
        Whole(full);
        half.LowRankAdjunct = new LowRankAdjunct { Terms = [] };
        Whole(half);

        void Whole(Tensor weight)
        {
            recorder.Weights.Clear();
            MaxwellModel.ProjectHead(backend, weight, [1, 2, 3], 1, chunkRows: 3);
            Assert.Same(weight, Assert.Single(recorder.Weights));
        }
    }

    private static void AssertDisposed(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<byte>()[0]; });

    public class Recorder : DispatchProxy
    {
        internal DeviceKind Device { get; set; } = DeviceKind.Cpu;
        internal CpuBackend? Cpu { get; set; }
        internal bool FailSecond { get; set; }
        internal List<Tensor> Weights { get; } = [];
        internal List<Tensor> Outputs { get; } = [];
        internal Tensor? Input { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device") return Device;
            if (targetMethod?.Name != nameof(IBackend.Linear) || args is not [Tensor output, Tensor input, Tensor weight, null])
                throw new InvalidOperationException($"Unexpected call {targetMethod?.Name}.");
            if (Weights.Count > 0)
            {
                AssertDisposed(Weights[^1]);
                AssertDisposed(Outputs[^1]);
                Assert.Same(Input, input);
            }
            Input = input;
            Weights.Add(weight);
            Outputs.Add(output);
            Cpu?.Linear(output, input, weight, null);
            if (FailSecond && Weights.Count == 2) throw new OutOfMemoryException("Injected after projection.");
            return null;
        }
    }
}
