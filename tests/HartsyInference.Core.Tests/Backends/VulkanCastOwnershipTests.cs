using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class VulkanCastOwnershipTests
{
    [Theory]
    [InlineData(-1, -1, -1)]
    [InlineData(0, 4096, 0)]
    [InlineData(512, 4096, 512)]
    public void SnapshotChargesBothCastStagesAndOneSharedSpanWithoutInventingRoom(long free, long total, long available)
    {
        using Tensor a = new(new TensorShape(8), DType.BF16);
        using Tensor b = new(a.Shape, a.DType);
        using Tensor c = new(a.Shape, a.DType);
        using VulkanBuffer first = Buffer(16), second = Buffer(16), span = Buffer(272), separate = Buffer(20);
        using VulkanBuffer f32 = Buffer(32), f16 = Buffer(16);
        VulkanAliasedGroup group = new(span, [first, second], 256);
        Dictionary<VulkanBuffer, (VulkanAliasedGroup Group, int Index)> groups = new() { [first] = (group, 0), [second] = (group, 1) };
        Dictionary<Tensor, VulkanBuffer> weights = new() { [a] = first, [b] = second, [c] = separate };
        Dictionary<Tensor, Dictionary<DType, (VulkanBuffer Buffer, long Bytes)>> casts = new()
        {
            [c] = new() { [DType.F32] = (f32, 32), [DType.F16] = (f16, 16) },
        };

        DeviceMemoryUsage usage = VulkanGpuTransferHelper.WeightUsage(free, total, weights, casts, groups);
        Assert.Equal(48, usage.WeightCastBytes);
        Assert.Equal(272 + 20 + 48, usage.WeightBytes);
        Assert.Equal((free, total, available), (usage.FreeBytes, usage.TotalBytes, usage.AvailableBytes));
        Assert.Equal((-1L, -1L, -1L), (usage.PoolReservedBytes, usage.PoolUsedBytes, usage.ActivationBytes));
        weights.Remove(a);
        Assert.Equal(usage, VulkanGpuTransferHelper.WeightUsage(free, total, weights, casts, groups));
        weights.Remove(b);
        casts.Clear();
        usage = VulkanGpuTransferHelper.WeightUsage(free, total, weights, casts, groups);
        Assert.Equal(20, usage.WeightBytes);
        Assert.Equal(0, usage.WeightCastBytes);

        // No device or allocation. A null handle makes disposal a no-op.
        static VulkanBuffer Buffer(ulong bytes) => new(0, null!, 0, default, bytes, default);
    }

    [Fact]
    public void OutputActivationsCannotAliasOrPopulateTheWeightCache()
    {
        Check(DType.F32, DType.F16, null);
        Check(DType.F16, DType.BF16, DType.F32);
        Check(DType.BF16, DType.F16, DType.F32);
        Check(DType.F8E4M3, DType.F32, DType.F16);
        Check(DType.Q4_0, DType.F32, DType.F16);
        Assert.False(VulkanBackend.CastRoute(DType.F32, DType.F16, output: false, saturate: true).Cache);

        static void Check(DType from, DType to, DType? via)
        {
            Assert.Equal((via, true), VulkanBackend.CastRoute(from, to, output: false, saturate: false));
            Assert.Equal((via, false), VulkanBackend.CastRoute(from, to, output: true, saturate: false));
            if (via is not DType mid) return;
            Assert.Null(VulkanBackend.CastRoute(from, mid, output: false, saturate: false).Via);
            Assert.Null(VulkanBackend.CastRoute(mid, to, output: false, saturate: false).Via);
        }
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ResidencyTracksOnlyExplicitWeightsWithoutUploadingMisses()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        backend.CacheWeightCasts = false;
        using Tensor source = new(new TensorShape(128), DType.F32);
        using Tensor output = new(source.Shape, source.DType);
        source.AsSpan<float>().Fill(1.5f);
        long empty = backend.GetDeviceMemoryUsage().WeightBytes;
        Assert.False(backend.IsWeightResident(source));
        Assert.Equal(empty, backend.GetDeviceMemoryUsage().WeightBytes);
        backend.PreloadWeights([source]);
        try
        {
            Assert.True(backend.IsWeightResident(source));
            backend.Add(output, source, source);
            Assert.False(backend.IsWeightResident(output));
            Assert.True(backend.IsWeightResident(source));
            Assert.Equal(3f, output.AsReadOnlySpan<float>()[0]);
        }
        finally
        {
            backend.FreeWeights([source]);
        }
        Assert.False(backend.IsWeightResident(source));
        Assert.Equal(empty, backend.GetDeviceMemoryUsage().WeightBytes);
    }

    [VulkanF16DeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ReadingAPrivateCastOfAPreloadedWeightLeavesTheSourceReusable()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        backend.CacheWeightCasts = true;
        using Tensor source = new(new TensorShape(128), DType.F32);
        source.AsSpan<float>().Fill(1.5f);
        long empty = backend.MemoryStats.cachedTensorBytes;
        backend.PreloadWeights([source]);
        try
        {
            long preloaded = backend.MemoryStats.cachedTensorBytes;
            for (int i = 0; i < 2; i++)
            {
                using Tensor result = new(source.Shape, DType.F16);
                backend.CastToF16(result, source);
                Assert.Equal((Half)1.5f, result.AsReadOnlySpan<Half>()[0]);
                Assert.Equal(preloaded, backend.MemoryStats.cachedTensorBytes);
            }
        }
        finally
        {
            backend.FreeWeights([source]);
        }
        Assert.Equal(empty, backend.MemoryStats.cachedTensorBytes);
    }
}
