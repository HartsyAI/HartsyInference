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
        Assert.Throws<OutOfHostMemoryException>(() => FastFramesLoadProfile.ReservePrompt(reading, 40, default));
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
