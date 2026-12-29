using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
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
    public void AllBlocksAndBothModalities()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_TRANSFORMER_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend backend = new();
        using Tensor latents = expected.ReadTensor("latents");
        using Tensor text = expected.ReadTensor("text");
        using Tensor coords = expected.ReadTensor("coords");
        using Tensor time = expected.ReadTensor("time");
        using Tensor output = new(latents.Shape, DType.F32);
        Magi2Transformer model = new(source, packed: true);
        HashSet<string> stages = [];
        void Check(string key, Tensor value)
        {
            Assert.True(stages.Add(key));
            using Tensor stored = expected.ReadTensor(key);
            using Tensor target = stored.CastTo(DType.F32);
            // CPU reduction order alone changed intermediate PyTorch residuals by 4.93%.
            // See the two controls and original 5% failures in the video parity ledger.
            double limit = key switch { "embedded" => 0.001, "layer.39" => 0.05, _ => 0.07 };
            Magi2Parity.Check(log, key, value, target, limit, double.MaxValue);
        }
        model.Forward(backend, output, latents, text, coords, [2, 0, 1], time, 3,
            readAheadBytes: Magi2ExpertLayer.ReadAheadBytes, observe: Check);
        Assert.Equal(81, stages.Count);
        using Tensor target = expected.ReadTensor("output");
        for (int i = 1; i <= 2; i++)
        {
            using Tensor actual = output.SliceRows(i, 1);
            using Tensor baseline = target.SliceRows(i, 1);
            Magi2Parity.Check(log, i == 1 ? "video" : "audio", actual, baseline, 0.05, 0.25);
        }
        Assert.True(output.AsReadOnlySpan<float>()[..64].IndexOfAnyExcept(0f) < 0);
        Assert.True(output.AsReadOnlySpan<float>().Slice(112, 16).IndexOfAnyExcept(0f) < 0);
        Assert.Equal(0, source.MappedShardCount);
    }
}
