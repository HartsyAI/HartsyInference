using HartsyInference.Core.Backends;
using HartsyInference.Tests.Shared;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

public sealed class Magi2TransformerTests(ITestOutputHelper log)
{
    [Fact]
    public void SortsStablyAndIgnoresOnlyTrailingTextPadding()
    {
        int[] order = Magi2Transformer.Order([2, 0, 1, 0, 2, 1, 2], 6, out int[] sizes);
        Assert.Equal([1, 3, 2, 5, 0, 4], order);
        Assert.Equal([2, 2, 2], sizes);
        Assert.Throws<ArgumentException>(() => Magi2Transformer.Order([0, 1], 1, out _));
        Assert.Throws<ArgumentException>(() => Magi2Transformer.Order([3], 1, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => Magi2Transformer.Order([1], 0, out _));
    }

    [Fact]
    public void RescalesTimeAndCentersSpaceBeforeRotation()
    {
        float[] coordinates = [1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 1, 1, 0, 3, 4, 4, 5, 7, 7];
        Assert.Equal([2f, 2f, -1f, -3f, 1f, 0f, 0f, 0f], Magi2Transformer.Positions(coordinates, [1, 0]));
    }

    [Fact]
    public void FinishesSinkhornOnDestinationRowsBeforeTransposing()
    {
        float[] matrix = [1, 1, 1, 1, 2, 0, 0, 0, 0, 3, 0, 0, 1, 0, 1, 0];
        Magi2Block.FinishMix(matrix);
        Assert.Equal([0.25f, 1, 0, 0.5f, 0.25f, 0, 1, 0, 0.25f, 0, 0, 0.5f, 0.25f, 0, 0, 0], matrix);
    }

    [Magi2Fact("MAGI2_TRANSFORMER_REFERENCE")]
    [Trait("Category", "Integration")]
    public void AllBlocksAndBothModalities() => Compare(isolated: false);

    [Magi2Fact("MAGI2_TRANSFORMER_REFERENCE")]
    [Trait("Category", "Integration")]
    public void EachBlockFromReferenceInput() => Compare(isolated: true);

    [Magi2Fact("MAGI2_TRANSFORMER_REFERENCE")]
    [Trait("Category", "GpuIntegration")]
    public void CudaBlocks() => Compare(isolated: true, cuda: true);

    [Magi2Fact("MAGI2_TRANSFORMER_REFERENCE")]
    [Trait("Category", "GpuIntegration")]
    public void CudaContinuous() => Compare(isolated: false, cuda: true);

    private void Compare(bool isolated, bool cuda = false)
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_TRANSFORMER_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend host = new();
        using IBackend? gpu = cuda ? GpuDevices.OpenCuda() : null;
        IBackend backend = gpu ?? host;
        backend.CacheWeightCasts = false;
        using Tensor latents = expected.ReadTensor("latents");
        using Tensor text = expected.ReadTensor("text");
        using Tensor coords = expected.ReadTensor("coords");
        using Tensor time = expected.ReadTensor("time");
        using Tensor output = new(latents.Shape, DType.F32);
        Magi2Transformer model = new(source, packed: true);
        HashSet<string> stages = [];
        List<string> failures = [];
        void CompareTensor(string key, Tensor value, Tensor target, double limit, double max)
        {
            // A late mismatch must not discard evidence for either output or any subsequent block.
            Exception? error = Record.Exception(() => Magi2Parity.Check(log, key, value, target, limit, max));
            if (error is not null)
                failures.Add($"{key} {error.Message}");
        }

        void Check(string key, Tensor value)
        {
            backend.OffloadActivation(value);
            Assert.True(stages.Add(key));
            using Tensor stored = expected.ReadTensor(key);
            using Tensor target = stored.CastTo(DType.F32);
            // CPU reduction order alone changed intermediate PyTorch residuals by 4.93%.
            // See the two controls and original 5% failures in the video parity ledger.
            double limit = isolated ? 0.01 : key switch { "embedded" => 0.001, "layer.39" => 0.05, _ => 0.07 };
            CompareTensor(key, value, target, limit, double.MaxValue);
        }
        if (isolated)
        {
            // Re-start each complete block from PyTorch's previous residual. This isolates a bad block
            // from upstream changes in the selected experts. The continuous test never resets a residual.
            using Tensor cos = new(new TensorShape(3, 96), DType.F32);
            using Tensor sin = new(cos.Shape, DType.F32);
            Magi2Transformer.BuildRope(coords, [1, 2, 0], cos, sin);
            using TensorReadAhead<Magi2ExpertRead> reader = new(static request => request.Load());
            using Magi2Residency residency = new(host, 2 * Magi2Residency.ExpertBytes);
            for (int i = 0; i < 40; i++)
            {
                using Tensor input = expected.ReadTensor(i == 0 ? "embedded" : $"layer.{i - 1}");
                using Tensor residual = input.CastTo(DType.F32);
                using Tensor scratch = new(residual.Shape, DType.F32);
                Magi2Block block = new(source, i, true, backend, [1, 1, 1], residency);
                block.Forward(residual, scratch, cos, sin, default, reader, Check);
            }
            Assert.Equal(80, stages.Count);
            Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
            Assert.Equal(0, source.MappedShardCount);
            return;
        }
        model.Forward(backend, output, latents, text, coords, [2, 0, 1], time, 3,
            readAheadBytes: Magi2ExpertLayer.ReadAheadBytes, observe: Check);
        Assert.Equal(81, stages.Count);
        using Tensor target = expected.ReadTensor("output");
        for (int i = 1; i <= 2; i++)
        {
            using Tensor actual = output.SliceRows(i, 1);
            using Tensor baseline = target.SliceRows(i, 1);
            CompareTensor(i == 1 ? "video" : "audio", actual, baseline, 0.05, 0.25);
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        Assert.True(output.AsReadOnlySpan<float>()[..64].IndexOfAnyExcept(0f) < 0);
        Assert.True(output.AsReadOnlySpan<float>().Slice(112, 16).IndexOfAnyExcept(0f) < 0);
        Assert.Equal(0, source.MappedShardCount);
    }
}
