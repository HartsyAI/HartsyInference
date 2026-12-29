using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Compares both matrices of layer 2, head 15, expert 255 against independently decoded BF16 weights.</summary>
[Trait("Category", "Integration")]
public sealed class Magi2ExpertParityTests(ITestOutputHelper output)
{
    [Magi2Fact]
    public void LastExpertMatchesReference()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        Compare("W_gate_up", Magi2ExpertMatrix.GateUp(source, 2, packed: true), expected);
        Compare("W_down", Magi2ExpertMatrix.Down(source, 2, packed: true), expected);
        Assert.Equal(0, source.MappedShardCount);
    }

    [Magi2Fact]
    public void RoutedTokenBatchMatchesReference()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend backend = new();
        Magi2ExpertLayer layer = new(source, 2, packed: true);
        using Tensor inputs = expected.ReadTensor("input");
        using Tensor target = expected.ReadTensor("output");
        using Tensor actual = new(inputs.Shape, DType.BF16);
        Assert.Equal(new TensorShape(4, 512), inputs.Shape);
        Assert.Throws<OperationCanceledException>(() =>
            layer.Forward(backend, actual, inputs, 15, 255, new CancellationToken(canceled: true)));
        layer.Forward(backend, actual, inputs, 15, 255);
        AssertClose("output", actual, target, 0.01, 0.025);
        Assert.Equal(0, source.MappedShardCount);
    }

    [Magi2Fact]
    public void RoutingHeadMatchesReference()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend backend = new();
        Magi2RoutedHead head = new(source, 2, 15, packed: true);
        using Tensor inputs = expected.ReadTensor("input");
        using Tensor rows = inputs.SliceRows(0, 2);
        using Tensor wide = rows.CastTo(DType.F32);
        using Tensor ids = new(new TensorShape(2, 8), DType.I32);
        using Tensor scores = new(ids.Shape, DType.F32);
        using Tensor targetIds = expected.ReadTensor("ids");
        using Tensor targetScores = expected.ReadTensor("weights");
        head.Route(backend, ids, scores, wide);
        Assert.Equal(targetIds.AsReadOnlySpan<int>().ToArray(), ids.AsReadOnlySpan<int>().ToArray());
        float max = 0;
        for (int i = 0; i < 16; i++)
            max = Math.Max(max, Math.Abs(scores.AsReadOnlySpan<float>()[i] - targetScores.AsReadOnlySpan<float>()[i]));
        output.WriteLine($"Maximum route weight error {max:G8}.");
        Assert.InRange(max, 0f, 1e-5f);
        using Tensor actual = new(rows.Shape, DType.BF16);
        using Tensor target = expected.ReadTensor("combined");
        head.Forward(backend, actual, rows);
        AssertClose("combined", actual, target, 0.01, 0.025);
        Assert.Equal(0, source.MappedShardCount);
    }

    private void Compare(string name, Magi2ExpertMatrix matrix, ShardedSafeTensorSet expected)
    {
        using Tensor actual = matrix.ReadBf16(15, 255);
        using Tensor target = expected.ReadTensor(name);
        AssertClose(name, actual, target, 1e-4, 0.001);
    }

    private void AssertClose(string name, Tensor actual, Tensor target, double relativeLimit, double absoluteLimit)
    {
        Assert.Equal(target.Shape, actual.Shape);
        Assert.Equal(DType.BF16, target.DType);
        Assert.Equal(DType.BF16, actual.DType);
        using Tensor actualFloat = actual.CastTo(DType.F32);
        using Tensor targetFloat = target.CastTo(DType.F32);
        ReadOnlySpan<float> values = actualFloat.AsReadOnlySpan<float>();
        ReadOnlySpan<float> baseline = targetFloat.AsReadOnlySpan<float>();
        double error = 0, norm = 0, max = 0;
        int changed = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double delta = (double)values[i] - baseline[i];
            if (delta != 0)
                changed++;
            error += delta * delta;
            norm += (double)baseline[i] * baseline[i];
            max = Math.Max(max, Math.Abs(delta));
        }
        double relative = Math.Sqrt(error / norm);
        output.WriteLine($"{name}: {changed}/{values.Length} differ, max abs {max:G8}, relative L2 {relative:G8}.");
        Assert.True(norm > 0 && double.IsFinite(norm));
        Assert.InRange(relative, 0, relativeLimit);
        Assert.InRange(max, 0, absoluteLimit);
    }

    private sealed class Magi2FactAttribute : FactAttribute
    {
        public Magi2FactAttribute()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") != "1")
                Skip = RealWeightsFactAttribute.MissingFileSkip(["MAGI2_W4A8", "MAGI2_REFERENCE"]);
        }
    }
}
