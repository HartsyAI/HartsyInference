using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.FastFrames;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class FastFramesLoadProfileTests
{
    private static PytorchTensorDescriptor Descriptor(DType type, int count, bool reorder = false) => new()
    {
        Name = "generator_ema.model._fsdp_wrapped_module.test",
        Shape = new TensorShape(count),
        DType = type,
        RequiresReorder = reorder,
    };

    private static SafeTensorHeader Header(IReadOnlyDictionary<string, long[]> expected, DType type)
    {
        Dictionary<string, SafeTensorDescriptor> tensors = new(StringComparer.Ordinal);
        foreach ((string name, long[] dimensions) in expected)
        {
            TensorShape shape = new(dimensions);
            tensors[name] = new SafeTensorDescriptor
            {
                Name = name, Shape = shape, DType = type, DataOffset = 0, ByteLength = Tensor.ComputeByteSize(shape, type),
            };
        }
        return new SafeTensorHeader
        {
            Tensors = tensors, Metadata = null, HeaderLength = 4088, DataStart = 4096,
            FileLength = 4096 + tensors.Values.Sum(t => t.ByteLength),
        };
    }

    [Fact]
    public void EveryRequiredSidecarProjectionOwnsAnF32CopyIncludingTheF32PixelDecoder()
    {
        SafeTensorHeader refiner = Header(FastFramesKvRefiner.ExpectedShapes(new(1536, 12, 30)), DType.BF16);
        FastFramesCompanion kv = FastFramesCompanion.Refiner(refiner);
        Assert.Equal(refiner.FileLength, kv.Mapped);
        Assert.Equal(2 * (refiner.FileLength - refiner.DataStart) + 128 * sizeof(float), kv.Retained);
        Assert.True(kv.Peak > kv.Retained);
        SafeTensorHeader decoder = Header(FastFramesPixelDecoder.ExpectedShapes(new(), prefixed: true), DType.F32);
        FastFramesCompanion pixel = FastFramesCompanion.Decoder(decoder);
        Assert.Equal(decoder.FileLength, pixel.Mapped);
        Assert.Equal(1536, pixel.DecoderConfig!.Dim);
        Assert.Equal(3, pixel.DecoderConfig.LowBlocks + pixel.DecoderConfig.HighBlocks);
        Assert.Equal(decoder.FileLength - decoder.DataStart, pixel.Retained);
        Assert.True(pixel.Peak > pixel.Retained);
    }

    [Fact]
    public void ComponentPeakIncludesEarlierCopiesAndOnlyTheMappingsOpenInThatPhase()
    {
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F32, 10)], true,
            new(50, 100, 900), new(1000, 200, 220), new(60, 70), new(100, 80, 90, 40));
        HostMemoryEstimate plan = profile.Estimate;
        Assert.Equal(1000, plan.OwnedBytes);
        Assert.Equal(480, plan.ConversionScratchBytes);
        Assert.Equal(1150, plan.MappedBytes);
        Assert.Equal(1670, plan.TotalBytes);
        Assert.Equal(1670, RecipeMemoryAdmission.CheckHostLimit(plan, new() { StorageOffload = "off" }, false, true));
        HostMemoryReading reading = new(4096, 4096, 39);
        Assert.Throws<OutOfHostMemoryException>(() => MemoryReservation.AcquireHost(reading, 40, default));
        Assert.Equal(4096, MemoryReservation.Available("host", 4096));
    }

    [Theory]
    [InlineData("file.pt", true)]
    [InlineData("FILE.PTH", true)]
    [InlineData("file.safetensors", false)]
    public void OnlyTrainingArchivesUseTheEnvelope(string path, bool training) =>
        Assert.Equal(training, FastFramesRecipe.IsTrainingCheckpoint(path));

    [Fact]
    public void TrainingWeightsAlwaysOwnStorageAndDoNotOverlapTheCompanionsDuringConversion()
    {
        PytorchTensorDescriptor[] tensors = [Descriptor(DType.F32, 100, true), Descriptor(DType.F16, 10)];
        HostMemoryEstimate gpu = FastFramesLoadProfile.FromDescriptors(tensors, false, new(600), new(100)).Estimate;
        // First tensor reorders into an extra 400 bytes, then converts into 200. Later 20 bytes are already F16.
        Assert.Equal(800, gpu.OwnedBytes);
        Assert.Equal(580, gpu.ConversionScratchBytes);
        Assert.Equal(700, gpu.MappedBytes);
        Assert.Equal(920, gpu.TotalBytes);
        Assert.Equal(800, gpu.FirmBytes);
        MemoryPolicy noStorage = new() { StorageOffload = "off" };
        Assert.Equal(920, RecipeMemoryAdmission.CheckHostLimit(gpu, noStorage, false, false));
        Assert.Equal(920, RecipeMemoryAdmission.CheckHostLimit(gpu, noStorage, false, true));
        HostMemoryEstimate cpu = FastFramesLoadProfile.FromDescriptors(tensors, true, new(200), new(100)).Estimate;
        Assert.Equal(800, cpu.OwnedBytes);
        Assert.Equal(360, cpu.ConversionScratchBytes);
        Assert.Equal(800, cpu.TotalBytes);
        Assert.Equal(740, RecipeMemoryAdmission.CheckHostLimit(cpu, noStorage, false, true));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void CpuProjectionScratchFollowsTheEncoderRegardlessOfTheGenerator(bool cpu, bool cpuText)
    {
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F32, 2)], cpu,
            new(0), new(0), encoder: new(1000, 100, 100, 300, 200), cpuText: cpuText);
        Assert.Equal((cpu ? 8 : 4) + 400 + (cpuText ? 200 : 0), profile.Estimate.OwnedBytes);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(5, 2)]
    [InlineData(81, 21)]
    public void ClipIncludesActualCpuRowsAndTheLastPixelCopyButNotTheEarlierCast(int frames, int latents)
    {
        FastFramesTransformer transformer = new(60, 70) { Layers = 30, Width = 1536 };
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F32, 10)], true,
            new(50, 100, 900), new(1000, 200, 220) { DecoderConfig = new() }, transformer,
            new(100, 80, 90, 40, 160L << 20), frames: frames);
        HostMemoryEstimate plan = profile.Estimate;
        HostVideoBudget clip = Assert.IsType<HostVideoBudget>(plan.Video);
        const long rgb = 832L * 480 * 3;
        const long decoded = 4 * rgb * sizeof(float);
        const long prompt = 512L * 4096 * sizeof(float);
        const long clean = 16L * 60 * 104 * sizeof(float);
        long rows = 2L * 30 * latents * 30 * 52 * 1536 * sizeof(float);
        long output = clean + 2 * decoded + Math.Max(0, frames - 4) * rgb;
        long history = 3L * 1536 * 30 * 52 * sizeof(float) * Math.Min(2, latents);
        Assert.Equal(new HostVideoBudget(frames, latents, rows, output, prompt) { DecoderHistoryBytes = history }, clip);
        Assert.Equal(520 + rows + output + prompt + history, plan.OwnedBytes);
        Assert.Equal(clip.RequiredBytes, profile.Preview(new(null, null, null), new(), VramTier.Auto, 0).Host!.Load!.RequiredBytes);
        Assert.Equal(plan.OwnedBytes, plan.FirmBytes);
        Assert.Equal(plan.OwnedBytes + 1150, plan.TotalBytes);
        Assert.Equal(plan.OwnedBytes, RecipeMemoryAdmission.CheckHostLimit(plan, new(), false, true));
        Assert.DoesNotContain(plan.Parts, part => part.Name.Contains("projection cast", StringComparison.Ordinal));

        long bytes = plan.OwnedBytes;
        HostMemoryReading machine = new(bytes * 2, bytes, bytes);
        MemoryFit preview = profile.Preview(machine, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("CPU frame K/V", preview.Reason);
        Assert.Equal(clip, preview.Host!.Estimate.Video);
        using (profile.Admit(machine, new(), false, default))
            Assert.Equal((bytes, bytes), MemoryReservation.PendingHost());
        HostMemoryReading shortfall = machine with { AvailableCommitBytes = bytes - 1 };
        MemoryFit blocked = profile.Preview(shortfall, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
        Assert.Equal(blocked.Reason, Assert.Throws<OutOfHostMemoryException>(() =>
            profile.Admit(shortfall, new(), false, default)).Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(40)]
    public void WarmFitChargesMissingBiasAndFreshRowsWithoutReacquiringWeights(long missing)
    {
        FastFramesTransformer transformer = new(60, 70) { Layers = 30, Width = 1536 };
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F32, 10)], true,
            new(50, 100, 900), new(1000, 200, 220), transformer, new(100, 80, 90, 40, 160L << 20), frames: 5);
        long work = profile.Estimate.Video!.RequiredBytes + missing;
        HostMemoryReading machine = new(work * 2, work, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, profile.Preview(machine, new(), VramTier.Auto).Verdict);
        MemoryFit warm = profile.Preview(machine, new(), VramTier.Auto, missing);
        Assert.Equal(MemoryFitVerdict.Unknown, warm.Verdict);
        Assert.Contains("Cached default components", warm.Reason);
        Assert.True(warm.Host!.Load!.Cached);
        Assert.Equal(work, warm.Host.Load.RequiredBytes);
        Assert.Equal(work, warm.Host.Load.CommitBytes);
        using MemoryReservation other = MemoryReservation.AcquireHost(machine, 1, default);
        MemoryFit shortfall = profile.Preview(machine, new(), VramTier.Auto, missing);
        Assert.Equal(MemoryFitVerdict.Infeasible, shortfall.Verdict);
        Assert.True(shortfall.Host!.Load!.BlockedByReservation);
    }

    [Fact]
    public void ExplicitCpuOffloadStagesTwoAdditionalLayers()
    {
        FastFramesTransformer transformer = new(60, 70) { Layers = 40, Width = 5120 };
        HostVideoBudget clip = FastFramesClip.Estimate(81, true, transformer, offload: true);
        Assert.Equal(2L * 42 * 21 * 1560 * 5120 * sizeof(float), clip.FrameCacheBytes);
    }

    [Fact]
    public void GpuRowsRemainUnknownUntilPlacementAndTheCpuEncoderCastCanDominate()
    {
        FastFramesTransformer transformer = new(60, 70) { Layers = 30, Width = 1536 };
        const long cast = 160L << 20;
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F32, 10)], false,
            new(0), new(0), transformer, new(0, 100, 100, 40, cast), cpuText: true, frames: 5);
        HostVideoBudget clip = Assert.IsType<HostVideoBudget>(profile.Estimate.Video);
        Assert.Null(clip.FrameCacheBytes);
        Assert.True(clip.RequiredBytes < cast);
        Assert.Equal(20 + 60 + 100 + 40 + cast, profile.Estimate.OwnedBytes);
        Assert.Contains("GPU placement determines", profile.Preview(new(null, null, null), new(), VramTier.Auto).Reason);
    }

    [Fact]
    public void TextKvUsesOnlySurplusAfterMandatoryRowsAndSkipsUnknownRam()
    {
        HostMemoryReading reading = new(1000, 800, 800);
        using CancellationTokenSource cancel = new();
        using (FastFramesHostWindow window = new(() => reading, 100, cancel.Token))
        {
            window.ReserveCache(500);
            Assert.Null(window.TryReserveText(201));
            using (IDisposable? claim = window.TryReserveText(200))
            {
                Assert.NotNull(claim);
                Assert.Equal((800L, 800L), MemoryReservation.PendingHost());
            }
            reading = reading with { AvailableCommitBytes = 799 };
            Assert.Null(window.TryReserveText(200));
            reading = new(null, null, null);
            Assert.Null(window.TryReserveText(1));
            Assert.Equal((600L, 600L), MemoryReservation.PendingHost());
            cancel.Cancel();
            Assert.Throws<OperationCanceledException>(() => window.TryReserveText(1));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void RolloutRechecksLiveCommitAndReleasesOnlyMaterializedRowsAndRgb()
    {
        HostMemoryReading reading = new(1200, 1000, 1000);
        using CancellationTokenSource cancel = new();
        using (FastFramesHostWindow window = new(() => reading, 200, cancel.Token))
        {
            Assert.Throws<OutOfHostMemoryException>(() => window.ReserveCache(801));
            Assert.Equal((200L, 200L), MemoryReservation.PendingHost());
            window.ReserveCache(800);
            Assert.Throws<InvalidOperationException>(() => window.ReserveCache(1));
            window.Recheck();
            window.Materialized(300);
            reading = new(1200, 700, 700);
            window.Recheck();
            Assert.Throws<OutOfHostMemoryException>(() => MemoryReservation.AcquireHost(reading, 1, default));
            window.DecoderMaterialized(40);
            Assert.Equal((660L, 660L), MemoryReservation.PendingHost());
            window.Materialized(500);
            window.Buffered(10);
            Assert.Equal((150L, 150L), MemoryReservation.PendingHost());
            reading = new(1200, 0, 150) { AnonymousRoomBytes = 150 };
            window.Recheck();
            reading = reading with { AvailableCommitBytes = 149 };
            Assert.Throws<OutOfHostMemoryException>(window.Recheck);
            cancel.Cancel();
            Assert.Throws<OperationCanceledException>(window.Recheck);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        // Resident GPU. No host K/V to retire, only buffered output.
        using (FastFramesHostWindow warm = new(() => reading, 149, default))
        {
            warm.Recheck();
            Assert.Equal((149L, 149L), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void AConversionPeaksWithEarlierOutputsAndReleasesItsSource()
    {
        PytorchTensorDescriptor[] tensors = [Descriptor(DType.F32, 5), Descriptor(DType.BF16, 10), Descriptor(DType.F32, 2)];
        HostMemoryEstimate cpu = FastFramesLoadProfile.FromDescriptors(tensors, true, new(0), new(0)).Estimate;
        Assert.Equal(80, cpu.OwnedBytes);
        Assert.Equal(12, cpu.ConversionScratchBytes);
        Assert.Equal(68, cpu.Parts[0].OwnedBytes);
        HostMemoryEstimate gpu = FastFramesLoadProfile.FromDescriptors(tensors, false, new(0), new(0)).Estimate;
        // BF16 and F16 have equal width but the conversion still needs two distinct buffers.
        Assert.Equal(50, gpu.OwnedBytes);
        Assert.Equal(34, gpu.Parts[0].OwnedBytes);
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void OnlyAnAllCpuClipCanIgnoreGpuOffloadAndVramLimits(bool cpu, bool cpuText)
    {
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F16, 100)],
            cpu, new(300), new(100), cpuText: cpuText);
        HostMemoryReading machine = new(8_000, 4_000, 4_000);
        MemoryPolicy zero = new() { RamReserve = "0", VramReserve = "0" };
        MemoryPolicy gpuLimits = zero with { CpuOffload = "off", VramLimit = "1GiB", VramReserve = "1MiB" };
        foreach (bool cached in new[] { false, true })
        {
            long? bias = cached ? 0 : null;
            using (profile.Admit(machine, zero, cached, default))
                Assert.DoesNotContain("cannot be guaranteed", profile.Preview(machine, zero, VramTier.Auto, bias).Reason);
            MemoryFit preview = profile.Preview(machine, gpuLimits, VramTier.Auto, bias);
            Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
            if (cpu && cpuText)
            {
                Assert.DoesNotContain("cannot be guaranteed", preview.Reason);
                using MemoryReservation? claim = profile.Admit(machine, gpuLimits, cached, default);
                Assert.Equal(cached ? 4_000 : 3_400, MemoryReservation.Available("host", 4_000));
            }
            else
            {
                Assert.Contains("cannot be guaranteed", preview.Reason);
                Assert.Throws<NotSupportedException>(() => profile.Admit(machine, gpuLimits, cached, default));
            }
            foreach (MemoryPolicy hard in new MemoryPolicy[]
            {
                new() { Mode = "gpu" }, new() { RamLimit = "1GiB" }, new() { RamReserve = "1" },
                new() { PinnedRamLimit = "0" }, new() { StorageOffload = "off" },
            })
            {
                Assert.Contains("cannot be guaranteed", profile.Preview(machine, hard, VramTier.Auto, bias).Reason);
                Assert.Throws<NotSupportedException>(() => profile.Admit(machine, hard, cached, default));
            }
            Assert.Equal(4_000, MemoryReservation.Available("host", 4_000));
        }
    }

    [Fact]
    public void ShortageRefusesBeforeOpeningWeightsAndColdClaimsReturnAfterLoad()
    {
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromDescriptors([Descriptor(DType.F16, 100)], true, new(300), new(100));
        HostMemoryReading machine = new(2_000, 600, 600);
        MemoryFit preview = profile.Preview(machine, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Equal(600, preview.Host!.Estimate.OwnedBytes);
        using (profile.Admit(machine, new(), false, default))
        {
            Assert.Equal(0, MemoryReservation.Available("host", 600));
            Assert.Equal(0, MemoryReservation.Available("commit", 600));
            Assert.Null(profile.Admit(machine, new(), true, default));
        }
        Assert.Equal(600, MemoryReservation.Available("host", 600));
        Assert.Equal(600, MemoryReservation.Available("commit", 600));
        foreach (HostMemoryReading limited in new[] { machine with { AvailableBytes = 599 }, machine with { AvailableCommitBytes = 599 } })
        {
            MemoryFit blocked = profile.Preview(limited, new(), VramTier.Auto);
            Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
            Assert.Equal(blocked.Reason, Assert.Throws<OutOfHostMemoryException>(() =>
                profile.Admit(limited, new(), false, default)).Message);
        }
        MemoryPolicy hard = new() { RamLimit = "1 GiB" };
        Assert.Equal(MemoryFitVerdict.Unknown, profile.Preview(machine, hard, VramTier.Auto).Verdict);
        Assert.Throws<NotSupportedException>(() => profile.Admit(machine, hard, false, default));
    }
}
