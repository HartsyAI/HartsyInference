using System.Globalization;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Exact CPU weight ownership, phase peaks and incremental admission for one DINOv3 image.</summary>
public sealed class Dinov3MemoryProfileTests
{
    private const long F32Weights = 1_212_514_304;
    private const long Margin = 4L << 20;
    private const long Workspace = Margin + sizeof(float) * (3 * 224 * 224 + 2 * 201 * 64 + 3 * 201 * 1024 + 2 * 201 * 4096);

    [Fact]
    public void F32BorrowsConsumedWeightsAndCommitsOnlyTheForwardWorkspace()
    {
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(Header(DType.F32));
        Assert.Equal(F32Weights, profile.MappedBytes);
        Assert.Equal(0, profile.OwnedBytes);
        Assert.Equal(Workspace, profile.WorkingBytes);
        Assert.Equal(F32Weights + Workspace, profile.PeakBytes);
        Assert.Equal(profile.PeakBytes, profile.Estimate.PeakBytes(false, _ => true));

        HostMemoryReading machine = new(4L << 30, profile.PeakBytes, Workspace);
        MemoryPolicy limits = new() { PinnedRamLimit = "0" };
        MemoryFit fit = profile.Assess(machine, limits, VramTier.Auto, cached: false, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Resident, fit.Verdict);
        Assert.Equal(profile.PeakBytes, fit.Host!.Estimate.TotalBytes);
        Assert.Equal(F32Weights, fit.Host.Estimate.MappedBytes);
        Assert.Equal(Workspace, fit.Host.Estimate.OwnedBytes);
        Assert.Collection(profile.Claims(machine, limits, cached: false),
            claim => Assert.Equal(new MemoryClaim("host", profile.PeakBytes, profile.PeakBytes), claim),
            claim => Assert.Equal(new MemoryClaim("commit", Workspace, Workspace), claim));
    }

    [Fact]
    public void ConversionAndEmbeddingPeaksAreDisjointAndWarmCopiesAreAlreadyCharged()
    {
        Dictionary<string, SafeTensorDescriptor> header = Header(DType.F32);
        Replace(header, "layer.0.mlp.up_proj.weight", DType.F16, 4096, 1024);
        Replace(header, "layer.1.mlp.down_proj.weight", DType.BF16, 1024, 4096);
        Replace(header, "embeddings.mask_token", DType.F16, 1, 1, 1024);
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(header);
        const long converted = 32L << 20;
        const long borrowed = F32Weights - converted;
        Assert.Equal(converted, profile.OwnedBytes);
        Assert.Equal(borrowed + converted / 2, profile.MappedBytes);
        Assert.Equal(F32Weights + converted / 2 + Margin, profile.PeakBytes);

        HostMemoryReading cold = new(null, profile.PeakBytes - 1, converted + Workspace);
        MemoryPolicy limits = new();
        MemoryFit refusal = profile.Assess(cold, limits, VramTier.Auto, cached: false, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, refusal.Verdict);
        Assert.Contains("conversion", refusal.Reason);
        Assert.Contains("Free 1 B", refusal.Reason);
        Assert.Equal(converted + Workspace, profile.Claims(cold, limits, cached: false)[1].RequiredBytes);

        HostMemoryReading warm = new(null, borrowed + Workspace, Workspace);
        Assert.Equal(MemoryFitVerdict.Resident, profile.Assess(warm, limits, VramTier.Auto, true, true).Verdict);
        Assert.Collection(profile.Claims(warm, limits, cached: true),
            claim => Assert.Equal(new MemoryClaim("host", borrowed + Workspace, borrowed + Workspace), claim),
            claim => Assert.Equal(new MemoryClaim("commit", Workspace, Workspace), claim));

        const long warmPeak = F32Weights + Workspace;
        MemoryPolicy exact = new() { RamLimit = warmPeak.ToString(CultureInfo.InvariantCulture) };
        MemoryFit reuse = profile.Assess(warm, exact, VramTier.Auto, cached: true, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Resident, reuse.Verdict);
        Assert.Equal(warmPeak, reuse.Estimate!.PeakResidentBytes);
        Assert.Contains("conversion", profile.Assess(cold, exact, VramTier.Auto, false, true).Reason);
        MemoryPolicy capped = new() { RamLimit = (warmPeak - 1).ToString(CultureInfo.InvariantCulture) };
        MemoryFit cappedFit = profile.Assess(warm, capped, VramTier.Auto, cached: true, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, cappedFit.Verdict);
        Assert.Contains("RAM limit", cappedFit.Reason);
        Assert.Contains("Raise the limit by 1 B", cappedFit.Reason);
    }

    [Fact]
    public void Bf16NeedsCommitForEveryWidenedCopyEvenIfPhysicalRoomIsPlentiful()
    {
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(Header(DType.BF16));
        Assert.Equal(F32Weights / 2, profile.MappedBytes);
        Assert.Equal(F32Weights, profile.OwnedBytes);
        HostMemoryReading machine = new(null, 3L << 30, F32Weights + Workspace - 1);
        MemoryFit fit = profile.Assess(machine, new(), VramTier.Auto, cached: false, requireCommit: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains("commit", fit.Reason);
        Assert.Contains("Free 1 B", fit.Reason);
        Assert.Equal(MemoryFitVerdict.Resident,
            profile.Assess(machine with { AvailableCommitBytes = F32Weights + Workspace }, new(), VramTier.Auto, false, true).Verdict);
    }

    [Fact]
    public void PlainFp8AndDoubleAreCastIntoTheSameSizeF32Destinations()
    {
        Dictionary<string, SafeTensorDescriptor> header = Header(DType.F32);
        Replace(header, "layer.0.mlp.up_proj.weight", DType.F8E4M3, 4096, 1024);
        Replace(header, "layer.0.mlp.down_proj.weight", DType.F64, 1024, 4096);
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(header);
        const long elements = 4096L * 1024;
        Assert.Equal(2 * elements * sizeof(float), profile.OwnedBytes);
        Assert.Equal(F32Weights - profile.OwnedBytes + elements * (1 + sizeof(double)), profile.MappedBytes);
        Assert.Equal(profile.MappedBytes + profile.OwnedBytes + Margin, profile.PeakBytes);
    }

    [Fact]
    public void MissingTelemetryAndExhaustionAreDistinctAndCommitCanBeInapplicable()
    {
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(Header(DType.F32));
        HostMemoryReading machine = new(null, profile.PeakBytes, null);
        MemoryFit Fit(HostMemoryReading reading, bool requireCommit = true) =>
            profile.Assess(reading, new(), VramTier.Auto, cached: false, requireCommit);

        Assert.Equal(MemoryFitVerdict.Unknown, Fit(machine).Verdict);
        Assert.Contains("commit", Fit(machine).Reason);
        Assert.Equal(MemoryFitVerdict.Resident, Fit(machine, requireCommit: false).Verdict);
        Assert.Single(profile.Claims(machine, new(), cached: false));
        Assert.Equal(MemoryFitVerdict.Infeasible, Fit(machine with { AvailableCommitBytes = 0 }).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, Fit(machine with { AvailableBytes = 0 }).Verdict);
        Assert.Equal(MemoryFitVerdict.Unknown, Fit(machine with { AvailableBytes = null }, false).Verdict);
    }

    [Fact]
    public void ForwardAbortsIfRequiredTelemetryIsLostAfterConversion()
    {
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(Header(DType.BF16));
        HostMemoryReading machine = new(null, long.MaxValue, long.MaxValue);
        using MemoryReservation lease = MemoryReservation.Acquire(profile.Claims(machine, new(), cached: true));
        HostMemoryReading unknown = machine with { AvailableCommitBytes = null };
        Assert.Contains("commit", Assert.Throws<HartsyInferenceException>(() =>
            profile.RecheckForward(lease, unknown, new(), requireCommit: true)).Message);
        Assert.Contains("physical RAM", Assert.Throws<HartsyInferenceException>(() =>
            profile.RecheckForward(lease, machine with { AvailableBytes = null }, new(), requireCommit: false)).Message);
        profile.RecheckForward(lease, unknown, new(), requireCommit: false);
    }

    [Fact]
    public void ReserveIsAppliedOnceToTheSamePhysicalReadingForFitAndClaims()
    {
        Dinov3MemoryProfile profile = Dinov3MemoryProfile.Read(Header(DType.F32));
        HostMemoryReading machine = new(null, profile.PeakBytes, null) { AnonymousRoomBytes = profile.PeakBytes + 1024 };
        MemoryPolicy limits = new() { RamReserve = "1 KiB" };
        Assert.Equal(MemoryFitVerdict.Resident, profile.Assess(machine, limits, VramTier.Auto, false, false).Verdict);
        Assert.Equal(profile.PeakBytes, Assert.Single(profile.Claims(machine, limits, false)).AvailableBytes);

        MemoryPolicy noStorage = limits with { StorageOffload = "off" };
        MemoryFit fit = profile.Assess(machine, noStorage, VramTier.Auto, cached: false, requireCommit: false);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains("physical RAM", fit.Reason);
        Assert.Equal(profile.PeakBytes - 1024, Assert.Single(profile.Claims(machine, noStorage, false)).AvailableBytes);
    }

    [Fact]
    public void RejectsTruncatedMismatchedAndUnprofiledTensorsBeforeConversion()
    {
        Dictionary<string, SafeTensorDescriptor> header = Header(DType.F16);
        const string key = "layer.23.mlp.up_proj.weight";
        header[key] = new SafeTensorDescriptor
        {
            Name = key, DType = DType.F16, Shape = new TensorShape(4096, 1024), DataOffset = 0, ByteLength = 0,
        };
        Assert.Contains(key, Assert.Throws<InvalidDataException>(() => Dinov3MemoryProfile.Read(header)).Message);
        Replace(header, key, DType.F16, 1024, 4096);
        Assert.Contains(key, Assert.Throws<InvalidDataException>(() => Dinov3MemoryProfile.Read(header)).Message);
        Replace(header, key, DType.I8, 4096, 1024);
        Assert.Contains(key, Assert.Throws<NotSupportedException>(() => Dinov3MemoryProfile.Read(header)).Message);
    }

    private static Dictionary<string, SafeTensorDescriptor> Header(DType dtype)
    {
        Dictionary<string, SafeTensorDescriptor> result = new(StringComparer.Ordinal);
        void Add(string name, params long[] shape) => Replace(result, name, dtype, shape);

        Add("embeddings.patch_embeddings.weight", 1024, 3, 16, 16);
        Add("embeddings.patch_embeddings.bias", 1024);
        Add("embeddings.cls_token", 1, 1, 1024);
        Add("embeddings.register_tokens", 1, 4, 1024);
        Add("embeddings.mask_token", 1, 1, 1024);
        for (int layer = 0; layer < 24; layer++)
        {
            string prefix = $"layer.{layer}.";
            foreach (string projection in new[] { "q", "k", "v", "o" })
            {
                Add($"{prefix}attention.{projection}_proj.weight", 1024, 1024);
                if (projection != "k") Add($"{prefix}attention.{projection}_proj.bias", 1024);
            }
            for (int norm = 1; norm <= 2; norm++)
            {
                Add($"{prefix}norm{norm}.weight", 1024);
                Add($"{prefix}norm{norm}.bias", 1024);
                Add($"{prefix}layer_scale{norm}.lambda1", 1024);
            }
            Add(prefix + "mlp.up_proj.weight", 4096, 1024);
            Add(prefix + "mlp.up_proj.bias", 4096);
            Add(prefix + "mlp.down_proj.weight", 1024, 4096);
            Add(prefix + "mlp.down_proj.bias", 1024);
        }
        Add("norm.weight", 1024);
        Add("norm.bias", 1024);
        return result;
    }

    private static void Replace(Dictionary<string, SafeTensorDescriptor> header, string key, DType dtype, params long[] dims)
    {
        TensorShape shape = new(dims);
        header[key] = new SafeTensorDescriptor
        {
            Name = key, DType = dtype, Shape = shape, DataOffset = 0, ByteLength = Tensor.ComputeByteSize(shape, dtype),
        };
    }
}
