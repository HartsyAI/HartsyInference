using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class SeedVr2LoadProfileTests
{
    [Fact]
    public void ReorderedViewsShareAStorageButRetainTwoIndependentCopies()
    {
        PytorchTensorDescriptor[] views =
        [
            new() { Name = "a", StorageKey = "0", Shape = new TensorShape(4, 4), DType = DType.F32 },
            new() { Name = "b", StorageKey = "0", Shape = new TensorShape(4, 4), DType = DType.F32, RequiresReorder = true },
        ];
        (ArchiveLoadPeak load, long casts) = SeedVr2LoadProfile.Official(views, cpu: true);
        Assert.Equal(64, load.Retained);
        Assert.Equal(32 + 64 + 64, load.Peak);
        Assert.Equal(128, casts);
        SeedVr2LoadProfile cpu = SeedVr2LoadProfile.Combine(load, casts + 40, 24, 12, 4096);
        Assert.Equal(256, cpu.Retained);
        Assert.Equal(268, cpu.Peak);
        Assert.Equal(4096, cpu.Mapped);
        Assert.Equal(0, SeedVr2LoadProfile.Official(views, cpu: false).Casts);
        SeedVr2LoadProfile gpu = SeedVr2LoadProfile.Combine(load, 0, 24, 12, 4096);
        Assert.Equal(160, gpu.Peak);
        Assert.Equal(88, gpu.Retained);
    }

    [Fact]
    public void MixedVaeCastsMatchTheCpuRestoreLoader()
    {
        using Tensor f32 = new(new TensorShape(8), DType.F32);
        using Tensor bf16 = new(new TensorShape(3), DType.BF16);
        using Tensor f16 = new(new TensorShape(5), DType.F16);
        Dictionary<string, Tensor> weights = new() { ["a"] = f32, ["b"] = bf16, ["c"] = f16 };
        long expected = SeedVr2LoadProfile.CpuCasts(weights.Select(pair => new SafeTensorDescriptor
        {
            Name = pair.Key, Shape = pair.Value.Shape, DType = pair.Value.DType,
            DataOffset = 0, ByteLength = Tensor.ComputeByteSize(pair.Value.Shape, pair.Value.DType),
        }));
        List<Tensor> owned = [];
        try
        {
            Dictionary<string, Tensor> actual = RestoreService.CastAllToF32(weights, owned);
            Assert.Same(f32, actual["a"]);
            Assert.Equal(32, expected);
            Assert.Equal(expected, owned.Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType)));
        }
        finally
        {
            foreach (Tensor copy in owned) copy.Dispose();
        }
    }

    [Fact]
    public void HostAndCommitAdmissionAreAtomicAndMappedStorageIsSeparate()
    {
        SeedVr2LoadProfile profile = new(640, 512, 8192);
        HostMemoryReading reading = new(16000, 1, 640) { AnonymousRoomBytes = 640 };
        Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(reading with { AvailableCommitBytes = 639 }, default));
        Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(reading with { AnonymousRoomBytes = 639 }, default));
        using (MemoryReservation? held = profile.Reserve(reading, default))
        {
            Assert.NotNull(held);
            Assert.Throws<OutOfHostMemoryException>(() => profile.Reserve(reading, default));
        }
        using MemoryReservation? retry = profile.Reserve(reading, default);
        Assert.NotNull(retry);
    }
}
