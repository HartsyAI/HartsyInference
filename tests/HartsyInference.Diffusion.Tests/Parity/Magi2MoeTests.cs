using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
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

    [MoeFact]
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
            Assert.Equal(baseline.Shape, actual.Shape);
            ReadOnlySpan<float> values = actual.AsReadOnlySpan<float>();
            ReadOnlySpan<float> referenceValues = baseline.AsReadOnlySpan<float>();
            double norm = 0, error = 0, max = 0;
            for (int i = 0; i < values.Length; i++)
            {
                double delta = (double)values[i] - referenceValues[i];
                norm += (double)referenceValues[i] * referenceValues[i];
                error += delta * delta;
                max = Math.Max(max, Math.Abs(delta));
            }
            double relative = Math.Sqrt(error / norm);
            output.WriteLine($"{stage}: max abs {max:G8}, relative L2 {relative:G8}.");
            Assert.InRange(relative, 0, 0.01);
            Assert.InRange(max, 0, 0.25);
        }

        layer.Forward(backend, result, input, [1, 1, 1], observe: CheckStage, observeIds: CheckIds);
        using Tensor wide = result.CastTo(DType.F32);
        CheckStage("output", wide);
        Assert.Equal(["normalized", "split", "heads", "routed", "shared", "specific", "output"], stages);
        Assert.Equal(16, heads);
        Assert.Equal(0, mismatches);

        using Tensor prefetched = new(result.Shape, result.DType);
        layer.Forward(backend, prefetched, input, [1, 1, 1], readAheadBytes: Magi2ExpertLayer.ReadAheadBytes);
        Assert.True(result.AsReadOnlySpan<ushort>().SequenceEqual(prefetched.AsReadOnlySpan<ushort>()));
        Assert.Equal(0, source.MappedShardCount);
    }

    private sealed class MoeFactAttribute : FactAttribute
    {
        public MoeFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") != "1")
                Skip = RealWeightsFactAttribute.MissingFileSkip(["MAGI2_W4A8", "MAGI2_MOE_REFERENCE"]);
        }
    }
}
