using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Exercise a real device hit, a host-resident hit and uncached SSD reads on the same routing head.</summary>
public sealed class Magi2DeviceTests(ITestOutputHelper log)
{
    [Magi2Fact]
    [Trait("Category", "GpuIntegration")]
    public void ThreeTiersMatchReference()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        string reference = Environment.GetEnvironmentVariable("MAGI2_REFERENCE")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet expected = ShardedSafeTensorSet.OpenFiles([reference]);
        using CpuBackend host = new();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        const long bytes = Magi2Residency.ExpertBytes;
        MoeExpertOffload device = CudaMoeOffload.CreateDeviceOnly(cuda, bytes, []);
        using Magi2Residency residency = new(host, 2 * bytes, device, cuda);
        using TensorReadAhead<Magi2ExpertRead> reader = new(static request => request.Load());
        using Tensor inputs = expected.ReadTensor("input");
        using Tensor rows = inputs.SliceRows(0, 2);
        using Tensor target = expected.ReadTensor("combined");
        using Tensor baseline = target.CastTo(DType.F32);
        Magi2RoutedHead head = new(source, 2, 15, packed: true);
        using Tensor ids = expected.ReadTensor("ids");
        for (int pass = 0; pass < 2; pass++)
        {
            using Tensor result = new(rows.Shape, DType.BF16);
            IBackend routing = pass == 0 ? cuda : host;
            head.Forward(routing, result, rows, observeIds: (_, selected) =>
            {
                routing.OffloadActivation(selected);
                Assert.True(selected.AsReadOnlySpan<int>().SequenceEqual(ids.AsReadOnlySpan<int>()));
            }, reader: reader, residency: residency);
            routing.OffloadActivation(result);
            using Tensor actual = result.CastTo(DType.F32);
            Magi2Parity.Check(log, $"pass {pass}", actual, baseline, 0.01, 0.025);
            log.WriteLine($"Device {device.Cache.Stats}, host {residency.Stats}, routes {device.Stats}");
            Assert.Equal(bytes, device.Cache.Stats.ResidentBytes);
            Assert.Equal(2 * bytes, residency.Stats.ResidentBytes);
            Assert.Equal(0, device.Cache.Stats.PinnedExperts);
            Assert.Equal(0, residency.Stats.PinnedExperts);
            Assert.False(reader.Pending);
        }
        // Fifteen different experts cannot fit in two host slots. Both passes must read cold experts.
        Assert.Equal(15, ids.AsReadOnlySpan<int>().ToArray().Distinct().Count());
        Assert.Equal(1, device.Cache.Stats.Hits);
        Assert.Equal(3, residency.Stats.Hits);
        // The one slot should hold the only expert selected twice.
        Assert.Equal(2, device.Stats.ResidentRows);
        Assert.Equal(32, device.Stats.HostRows + device.Stats.ResidentRows);
        // Repeat the same routes at the shared streaming threshold. The 13 cold experts must stay transient.
        int repeats = device.StreamRowThreshold;
        using Tensor batch = new(new TensorShape(2 * repeats, rows.Shape[1]), rows.DType);
        for (int i = 0; i < repeats; i++)
        {
            using Tensor pair = batch.SliceRows(i * 2, 2);
            rows.AsReadOnlySpan<ushort>().CopyTo(pair.AsSpan<ushort>());
        }
        using Tensor output = new(batch.Shape, DType.BF16);
        head.Forward(cuda, output, batch, reader: reader, residency: residency);
        cuda.OffloadActivation(output);
        using Tensor projected = output.CastTo(DType.F32);
        using Tensor referenceBatch = new(batch.Shape, DType.F32);
        host.Concat(referenceBatch, Enumerable.Repeat(baseline, repeats).ToArray(), 0);
        Magi2Parity.Check(log, "streamed", projected, referenceBatch, 0.01, 0.025);
        Assert.Equal(13 * repeats, device.Stats.StreamedRows);
        Assert.Equal(13 * bytes, device.Stats.StreamedBytes);
        Assert.Equal(bytes, device.Cache.Stats.ResidentBytes);
        Assert.Equal(2 * bytes, residency.Stats.ResidentBytes);
        residency.Dispose();
        MoeExpertOffload fresh = CudaMoeOffload.CreateDeviceOnly(cuda, bytes, []);
        using Magi2Residency cold = new(host, bytes, fresh, cuda);
        using Tensor first = new(batch.Shape, DType.BF16);
        long before = cuda.GetD2hSyncCount();
        head.Forward(cuda, first, batch, reader: reader, residency: cold);
        long readbacks = cuda.GetD2hSyncCount() - before;
        log.WriteLine($"Cold head readbacks {readbacks}");
        // Scores, offsets, token indices and ids may return to the host. No per-expert result readbacks.
        Assert.InRange(readbacks, 0L, 4L);
        cuda.OffloadActivation(first);
        using Tensor firstFloat = first.CastTo(DType.F32);
        Magi2Parity.Check(log, "first admission", firstFloat, referenceBatch, 0.01, 0.025);
        Assert.Equal(2 * repeats, fresh.Stats.ResidentRows);
        Assert.Equal(14 * repeats, fresh.Stats.StreamedRows);
        Assert.Equal(0, fresh.Stats.HostRows);
        Assert.Equal(0, fresh.Cache.Stats.PinnedExperts);
        Assert.Equal(0, cold.Stats.PinnedExperts);
        Assert.Equal(0, source.MappedShardCount);
    }
}
