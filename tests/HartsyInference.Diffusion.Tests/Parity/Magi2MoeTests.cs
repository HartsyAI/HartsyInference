using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Compare one layer 2 MoE branch with one BF16 token per modality against the PyTorch CPU reference.</summary>
public sealed class Magi2MoeTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(1, 1, 1, true)]
    [InlineData(0, 3, 0, true)]
    [InlineData(2, -1, 2, false)]
    [InlineData(1, 1, 0, false)]
    [InlineData(int.MaxValue, int.MaxValue, 5, false)]
    public void ChecksModalityLengths(int a, int b, int c, bool valid)
    {
        using Tensor x = new(new TensorShape(3, 6144), DType.BF16);
        using Tensor y = new(x.Shape, x.DType);
        if (valid)
            Magi2MoeLayer.Validate(x, y, [a, b, c]);
        else
            Assert.Throws<ArgumentException>(() => Magi2MoeLayer.Validate(x, y, [a, b, c]));
    }

    [Fact]
    public void DenseProjectionReadsOnlyRequestedGroup()
    {
        string path = Path.Combine(Path.GetTempPath(), $"magi2-{Guid.NewGuid():N}.safetensors");
        try
        {
            using Tensor storage = new(new TensorShape(6, 4), DType.BF16);
            for (int i = 0; i < storage.ElementCount; i++)
                storage.AsSpan<ushort>()[i] = (ushort)(i + 1);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["proj.weight"] = storage });
            using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
                new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
            Magi2Projection projection = new(source, "proj", 2, 4, 3, packed: false);
            using Tensor last = projection.Read(2);
            Assert.Equal(new TensorShape(2, 4), last.Shape);
            Assert.True(last.AsReadOnlySpan<ushort>().SequenceEqual(storage.AsReadOnlySpan<ushort>()[16..]));
            Assert.Throws<ArgumentOutOfRangeException>(() => projection.Read(-1));
            Assert.Throws<ArgumentOutOfRangeException>(() => projection.Read(3));
            Assert.Throws<InvalidDataException>(() => new Magi2Projection(source, "proj", 2, 4, 2, packed: false));
            Assert.Equal(0, source.MappedShardCount);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Magi2Fact("MAGI2_MOE_REFERENCE")]
    [Trait("Category", "Integration")]
    public void ThreeModalityRowsMatchReference()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_MOE_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend backend = new();
        Magi2MoeLayer layer = new(source, 2, packed: true);
        using Tensor input = expected.ReadTensor("input");
        using Tensor ids = expected.ReadTensor("ids");
        using Tensor result = new(input.Shape, DType.BF16);
        Assert.Equal(new TensorShape(16, 3, 8), ids.Shape);
        int heads = 0, mismatches = 0;
        List<string> stages = [];
        void CheckIds(int head, Tensor actual)
        {
            Assert.Equal(heads++, head);
            ReadOnlySpan<int> baseline = ids.AsReadOnlySpan<int>().Slice(head * 24, 24);
            for (int i = 0; i < 24; i++)
                if (baseline[i] != actual.AsReadOnlySpan<int>()[i])
                {
                    output.WriteLine($"Head {head}, slot {i}: expected {baseline[i]}, got {actual.AsReadOnlySpan<int>()[i]}.");
                    mismatches++;
                }
        }

        void CheckStage(string stage, Tensor actual)
        {
            stages.Add(stage);
            using Tensor target = expected.ReadTensor(stage);
            using Tensor baseline = target.CastTo(DType.F32);
            Magi2Parity.Check(output, stage, actual, baseline, 0.01, 0.25);
        }

        layer.Forward(backend, result, input, [1, 1, 1], observe: CheckStage, observeIds: CheckIds);
        using Tensor wide = result.CastTo(DType.F32);
        CheckStage("output", wide);
        Assert.Equal(["normalized", "split", "heads", "routed", "shared", "specific", "output"], stages);
        Assert.Equal(16, heads);
        Assert.Equal(0, mismatches);

        using Tensor prefetched = new(result.Shape, result.DType);
        using TensorReadAhead<Magi2ExpertRead> reader = new(static request => request.Load());
        layer.Forward(backend, prefetched, input, [1, 1, 1], reader: reader);
        Assert.True(result.AsReadOnlySpan<ushort>().SequenceEqual(prefetched.AsReadOnlySpan<ushort>()));
        Assert.Equal(0, source.MappedShardCount);
    }
}
