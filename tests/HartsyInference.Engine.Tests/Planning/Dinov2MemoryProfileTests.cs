using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(HartsyInference.Engine.Tests.Services.HostMemoryCountersCollection.Name)]
public sealed class Dinov2MemoryProfileTests
{
    private const long Margin = 4L << 20;

    [Fact]
    public void CpuNativeGridChargesTheLargestLiveBlockForEachPreset()
    {
        Check(Dinov2Preset.Small, 88_224_768, 26_367_408);
        Check(Dinov2Preset.Base, 346_318_848, 49_514_928);
        Check(Dinov2Preset.Large, 1_217_470_464, 64_946_608);
        Check(Dinov2Preset.LargeReg, 1_217_486_848, 65_126_832);
        Check(Dinov2Preset.Giant, 4_545_916_928, 118_256_048);

        static void Check(Dinov2Preset preset, long bytes, long workspace)
        {
            Dictionary<string, SafeTensorDescriptor> header = Header(preset, DType.F32);
            header.Add("embeddings.mask_token", Descriptor("embeddings.mask_token", new(1, preset.HiddenSize), DType.F32));
            DinoMemoryProfile plan = DinoMemoryProfile.Read(header, v3: false);
            Assert.Equal(preset, plan.Preset);
            Assert.Equal(0, plan.OwnedBytes);
            Assert.Equal(bytes, plan.MappedBytes);
            Assert.Equal(workspace + Margin, plan.WorkingBytes);
            Assert.Equal(bytes + workspace + Margin, plan.PeakBytes);
            HostMemoryReading exact = new(null, plan.PeakBytes, plan.WorkingBytes);
            MemoryFit fit = plan.Assess(exact, new(), VramTier.Auto, false, true);
            Assert.Equal(MemoryFitVerdict.Resident, fit.Verdict);
            Assert.Equal(new ImageEmbeddingBudget(false, 518, preset.SequenceLength, "embedding", plan.PeakBytes,
                plan.PeakBytes, 0, plan.WorkingBytes, plan.WorkingBytes, 0, plan.WorkingBytes), fit.Host!.ImageEmbedding);
            MemoryFit deficit = plan.Assess(exact with { AvailableBytes = plan.PeakBytes - 1 }, new(), VramTier.Auto, false, true);
            Assert.Equal(MemoryFitVerdict.Infeasible, deficit.Verdict);
            Assert.Contains("DINOv2 CPU embedding", deficit.Reason);
            Assert.Contains("Free 1 B", deficit.Reason);
        }
    }

    [Fact]
    public void MixedGiantChargesSourcePlusDestinationOnlyDuringConversion()
    {
        Dictionary<string, SafeTensorDescriptor> header = Header(Dinov2Preset.Giant, DType.BF16);
        const string first = "encoder.layer.0.mlp.weights_in.weight";
        const string last = "encoder.layer.39.mlp.weights_out.weight";
        header[first] = Descriptor(first, header[first].Shape, DType.F32);
        header[last] = Descriptor(last, header[last].Shape, DType.F16);
        DinoMemoryProfile plan = DinoMemoryProfile.Read(header, v3: false);
        const long borrowed = 8192L * 1536 * 4;
        const long owned = 4_545_916_928 - borrowed;
        Assert.False(plan.FullyConverted);
        Assert.Equal(owned, plan.OwnedBytes);
        Assert.Equal(borrowed + owned / 2, plan.MappedBytes);
        Assert.Equal(plan.MappedBytes + owned + Margin, plan.PeakBytes);
        HostMemoryReading cold = new(null, plan.PeakBytes, owned + plan.WorkingBytes);
        MemoryFit fit = plan.Assess(cold, new(), VramTier.Auto, false, true);
        Assert.Equal(MemoryFitVerdict.Resident, fit.Verdict);
        Assert.Contains("conversion", fit.Reason);
        Assert.Contains("commit", plan.Assess(cold with { AvailableCommitBytes = owned }, new(), VramTier.Auto, false, true).Reason);
        HostMemoryReading warm = new(null, borrowed + plan.WorkingBytes, plan.WorkingBytes);
        Assert.Equal(MemoryFitVerdict.Resident, plan.Assess(warm, new(), VramTier.Auto, true, true).Verdict);
        Assert.Equal(borrowed + owned + plan.WorkingBytes, plan.EstimateFor(true).PeakResidentBytes);
        Assert.Contains("RAM limit", plan.Assess(warm, new() { RamLimit = "4GiB" }, VramTier.Auto, true, true).Reason);
    }

    [Fact]
    public void FullyConvertedWarmWeightsNeedWorkspaceOnlyButStillCountAgainstTheCap()
    {
        Dictionary<string, SafeTensorDescriptor> header = Header(Dinov2Preset.Giant, DType.F16);
        header["embeddings.mask_token"] = Descriptor("embeddings.mask_token", new(1, 1536), DType.F32);
        DinoMemoryProfile plan = DinoMemoryProfile.Read(header, v3: false);
        Assert.True(plan.FullyConverted);
        HostMemoryReading room = new(null, plan.WorkingBytes, plan.WorkingBytes);
        MemoryFit fit = plan.Assess(room, new(), VramTier.Auto, cached: true, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Resident, fit.Verdict);
        Assert.Equal(0, fit.Host!.Estimate.MappedBytes);
        Assert.Equal(plan.WorkingBytes, fit.Host.Estimate.TotalBytes);
        Assert.Equal(plan.OwnedBytes + plan.WorkingBytes, fit.Estimate!.PeakResidentBytes);
        MemoryFit capped = plan.Assess(room, new() { RamLimit = "4GiB" }, VramTier.Auto, cached: true, requireCommit: true);
        Assert.Equal("RAM limit", capped.Host!.ImageEmbedding!.Shortfall!.Resource);
    }

    [Fact]
    public void WarmHubViewsStillNeedTheEntireFusedMapping()
    {
        DinoMemoryProfile plan = DinoMemoryProfile.Read(Dinov2HubInventoryTests.Header(), v3: false);
        Assert.False(plan.FullyConverted);
        HostMemoryReading room = new(null, plan.MappedBytes + plan.WorkingBytes - 1, plan.WorkingBytes);
        MemoryFit fit = plan.Assess(room, new(), VramTier.Auto, cached: true, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(plan.MappedBytes, fit.Host!.Estimate.MappedBytes);
        Assert.Equal(1, fit.Host.ImageEmbedding!.Shortfall!.DeficitBytes);
    }

    [Fact]
    public void AnotherLeaseMaterializingDuringTheProbeForcesANewReading()
    {
        DinoMemoryProfile plan = DinoMemoryProfile.Read(Dinov2HubInventoryTests.Header(), v3: false);
        Assert.True(plan.HubLayout);
        Assert.Equal(Dinov2Preset.LargeReg, plan.Preset);
        Assert.Equal(1_217_486_848, plan.MappedBytes);
        HostMemoryReading machine = new(null, plan.PeakBytes + 1, plan.WorkingBytes);
        using MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim("host", 1, long.MaxValue)]);
        using MemoryReservation lease = MemoryReservation.Acquire(plan.Claims(machine, new(), cached: false));
        int samples = 0;
        Assert.Throws<OutOfHostMemoryException>(() => plan.Recheck(lease, () =>
        {
            if (++samples == 1)
            {
                other.Materialized("host", 1);
                return machine;
            }
            return machine with { AvailableBytes = plan.PeakBytes - 1 };
        }, new(), requireCommit: true));
        Assert.Equal(2, samples);
    }

    [Theory]
    [InlineData("host")]
    [InlineData("commit")]
    public void PreviewRetriesWhenAnAllocationReplacesAPendingClaimDuringTheReading(string resource)
    {
        DinoMemoryProfile plan = DinoMemoryProfile.Read(Dinov2HubInventoryTests.Header(), v3: false);
        HostMemoryReading exact = new(null, plan.PeakBytes, plan.WorkingBytes);
        using MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim(resource, 1, long.MaxValue)]);
        int probes = 0;
        (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(() =>
        {
            if (++probes == 1)
            {
                other.Materialized(resource, 1);
                return exact;
            }
            return resource == "host" ? exact with { AvailableBytes = plan.PeakBytes - 1 }
                : exact with { AvailableCommitBytes = plan.WorkingBytes - 1 };
        }, default);

        Assert.Equal(2, probes);
        Assert.Equal(raw, available);
        MemoryFit fit = plan.Assess(available, new(), VramTier.Auto, cached: false, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(1L, fit.Host!.ImageEmbedding!.Shortfall!.DeficitBytes);
    }

    [Fact]
    public void PreviewBoundsRetriesAndSeparatesOverlappingRetirementsFromPromisesStillPending()
    {
        using MemoryReservation other = MemoryReservation.Acquire(
            [new MemoryClaim("host", 4, 10), new MemoryClaim("commit", 10, 10)]);
        HostMemoryReading reading = new(100, 1, 9, PinnedBytes: 3) { AnonymousRoomBytes = 9 };
        int probes = 0;
        (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(() =>
        {
            ++probes;
            other.Materialized("host", probes == 1 ? 1 : 2);
            other.Materialized("commit", probes == 1 ? 2 : 6);
            return reading;
        }, default);

        Assert.Equal(2, probes);
        Assert.Equal(reading with { AvailableBytes = 0, AnonymousRoomBytes = 7, AvailableCommitBytes = 3 }, raw);
        Assert.Equal(raw with { AnonymousRoomBytes = 6, AvailableCommitBytes = 1 }, available);
        Assert.Equal((1L, 2L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void PreviewPreservesUnknownFieldsAndCancellationWithoutChangingClaims()
    {
        using MemoryReservation other = MemoryReservation.Acquire(
            [new MemoryClaim("host", 1, 10), new MemoryClaim("commit", 1, 10)]);
        HostMemoryReading missing = new(null, null, 0);
        int probes = 0;
        (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(() =>
        {
            ++probes;
            return missing;
        }, default);
        Assert.Equal(1, probes);
        Assert.Equal(missing, raw);
        Assert.Equal(missing, available);
        Assert.Null(MemoryReservation.AvailableHost(default).AvailableCommitBytes);

        using CancellationTokenSource stop = new();
        Assert.Throws<OperationCanceledException>(() => MemoryReservation.SampleHost(() =>
        {
            stop.Cancel();
            return missing;
        }, stop.Token));
        Assert.Equal((1L, 1L), MemoryReservation.PendingHost());
    }

    private static Dictionary<string, SafeTensorDescriptor> Header(Dinov2Preset preset, DType dtype) =>
        Dinov2InventoryTests.Shapes(preset).ToDictionary(pair => pair.Key,
            pair => Descriptor(pair.Key, pair.Value, dtype), StringComparer.Ordinal);

    private static SafeTensorDescriptor Descriptor(string name, TensorShape shape, DType dtype) => new()
    {
        Name = name, DType = dtype, Shape = shape, DataOffset = 0, ByteLength = Tensor.ComputeByteSize(shape, dtype),
    };
}
