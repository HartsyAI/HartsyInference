using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Diffusion.Streaming;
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

        // Use the host implementation of the device cache so this exercises the lease path without CUDA.
        const long bytes = Magi2Residency.ExpertBytes;
        using CpuBackend host = new();
        MoeExpertOffload offload = new(new HostExpertCache(bytes), null, new DecayedLfuHysteresisPolicy(1, 0));
        using Magi2Residency residency = new(host, 2 * bytes + 1, offload);
        using TensorReadAhead<Magi2ExpertRead> reader = new(static request => request.Load());
        using Tensor cached = new(rows.Shape, DType.BF16);
        for (int pass = 0; pass < 2; pass++)
        {
            head.Forward(backend, cached, rows, reader: reader, residency: residency);
            Assert.True(actual.AsReadOnlySpan<ushort>().SequenceEqual(cached.AsReadOnlySpan<ushort>()));
            Assert.Equal(2 * bytes, residency.Stats.ResidentBytes);
            Assert.Equal(bytes, offload.Cache.Stats.ResidentBytes);
            Assert.Equal(0, residency.Stats.PinnedExperts);
            Assert.Equal(0, offload.Cache.Stats.PinnedExperts);
            Assert.False(reader.Pending);
        }
        Assert.True(offload.Stats.ResidentRows > 0);
        Assert.Equal(32, offload.Stats.ResidentRows + offload.Stats.HostRows);
        Assert.Equal(0, source.MappedShardCount);
    }

    [Magi2Fact]
    public void PrefetchedBankSamplesMatchEveryRoutedLayer()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        Assert.True(expected.Inventory.ContainsKey("bank_sha256"), "Regenerate MAGI2_REFERENCE with --all-layers.");
        using Tensor hashes = expected.ReadTensor("bank_sha256");
        Assert.Equal(new TensorShape(72, 32), hashes.Shape);
        Assert.Equal(DType.U8, hashes.DType);
        using TensorReadAhead<Magi2ExpertRead> reader = new(static request => request.Load());
        for (int layer = 2; layer <= 37; layer++)
        {
            Magi2ExpertRead gate = new(Magi2ExpertMatrix.GateUp(source, layer, packed: true), 15, 255);
            Magi2ExpertRead down = new(Magi2ExpertMatrix.Down(source, layer, packed: true), 15, 255);
            reader.Start(gate);
            using Tensor first = reader.Take(gate);
            reader.Start(down);
            CheckDigest(first, 2 * (layer - 2), layer, "gate/up");
            using Tensor second = reader.Take(down);
            CheckDigest(second, 2 * (layer - 2) + 1, layer, "down");
        }
        Assert.Equal(0, source.MappedShardCount);

        void CheckDigest(Tensor matrix, int row, int layer, string projection)
        {
            Span<byte> digest = stackalloc byte[32];
            SHA256.HashData(matrix.AsReadOnlySpan<byte>(), digest);
            Assert.True(hashes.AsReadOnlySpan<byte>().Slice(row * 32, 32).SequenceEqual(digest),
                $"Layer {layer} {projection} BF16 bytes differ from the reference.");
        }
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
        Magi2Parity.Check(output, name, actualFloat, targetFloat, relativeLimit, absoluteLimit);
    }
}

internal static class Magi2Parity
{
    internal static void Check(ITestOutputHelper output, string name, Tensor actualFloat, Tensor targetFloat,
        double relativeLimit, double absoluteLimit)
    {
        Assert.Equal(targetFloat.Shape, actualFloat.Shape);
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

}

internal sealed class Magi2FactAttribute : FactAttribute
{
    public Magi2FactAttribute(string reference = "MAGI2_REFERENCE")
    {
        if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") != "1")
            Skip = RealWeightsFactAttribute.MissingFileSkip(["MAGI2_W4A8", reference]);
    }
}
