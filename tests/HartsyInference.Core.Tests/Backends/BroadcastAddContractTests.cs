using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>BroadcastAdd must reject incomplete rows before accessing either operand.</summary>
public sealed class BroadcastAddContractTests
{
    [Fact]
    public void VulkanDispatchChecksTheDeviceGroupLimitBeforeAllocation()
    {
        const uint MaxGroups = 65535;
        const long MaxElements = (long)MaxGroups * 256;
        Assert.Equal(1u, VulkanBackend.BroadcastAddGroups(1, MaxGroups));
        Assert.Equal(MaxGroups, VulkanBackend.BroadcastAddGroups(MaxElements, MaxGroups));
        Assert.Throws<ArgumentOutOfRangeException>(() => VulkanBackend.BroadcastAddGroups(MaxElements + 1, MaxGroups));
        Assert.Equal(16777216u, VulkanBackend.BroadcastAddGroups(uint.MaxValue, uint.MaxValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => VulkanBackend.BroadcastAddGroups((long)uint.MaxValue + 1, uint.MaxValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => VulkanBackend.BroadcastAddGroups(1, 0));
    }

    [Fact]
    public void VulkanStorageChecksActualDescriptorSpanIncludingWordPadding()
    {
        const uint Limit = 128 * 1024 * 1024;
        Assert.True(VulkanBackend.BroadcastAddGroups(Limit / 4L + 1, uint.MaxValue) > 0);
        VulkanBackend.ValidateBroadcastAddStorage(Limit, 4, Limit, null, DType.F32, DType.F32);
        Assert.Equal("hidden", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(Limit + 4, 4, Limit, null, DType.F32, DType.F32)).ParamName);
        Assert.Equal("bias", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(Limit, Limit + 4, Limit, null, DType.F32, DType.F32)).ParamName);

        VulkanBackend.ValidateBroadcastAddStorage(6, 2, 8, null, DType.F16, DType.F16);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(6, 2, 7, null, DType.F16, DType.F16));
        VulkanBackend.ValidateBroadcastAddStorage(uint.MaxValue - 3, 4, uint.MaxValue, null, DType.F16, DType.F16);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(uint.MaxValue - 1, 4, uint.MaxValue, null, DType.F16, DType.F16));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(ulong.MaxValue, 4, uint.MaxValue, null, DType.F32, DType.F32));
    }

    [Fact]
    public void VulkanStorageChecksSourceAndDestinationOfBiasCasts()
    {
        VulkanBackend.ValidateBroadcastAddStorage(12, 24, 24, 6, DType.F32, DType.F16);
        Assert.Equal("bias", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(12, 24, 20, 6, DType.F32, DType.F16)).ParamName);
        VulkanBackend.ValidateBroadcastAddStorage(12, 6, 12, 3, DType.F16, DType.F32);
        VulkanBackend.ValidateBroadcastAddStorage(6, 3, 8, 3, DType.F8E4M3, DType.F16);
        VulkanBackend.ValidateBroadcastAddStorage(12, 3, 12, 3, DType.F8E4M3, DType.F32);
        Assert.Equal("bias", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(8, 3, 10, 3, DType.F8E4M3, DType.F32)).ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(4, 4, uint.MaxValue, long.MaxValue, DType.F16, DType.F32));
    }

    [Fact]
    public void VulkanStorageChecksF32IntermediateOnlyForAnUncachedHalfToHalfBiasCast()
    {
        VulkanBackend.ValidateBroadcastAddStorage(12, 12, 24, 6, DType.BF16, DType.F16);
        VulkanBackend.ValidateBroadcastAddStorage(12, 12, 24, 6, DType.F16, DType.BF16);
        Assert.Equal("bias", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(12, 12, 20, 6, DType.BF16, DType.F16)).ParamName);
        Assert.Equal("bias", Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(12, 12, 20, 6, DType.F16, DType.BF16)).ParamName);

        VulkanBackend.ValidateBroadcastAddStorage(12, 12, 20, null, DType.BF16, DType.F16);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VulkanBackend.ValidateBroadcastAddStorage(12, 24, 20, null, DType.BF16, DType.F16));
    }

    [Fact]
    public void CpuChecksShapeBeforeReadingBias()
    {
        using CpuBackend backend = new();
        CheckInvalid(backend, sharedRow: false);
        CheckRows(backend, DType.F32);
    }

    [Fact]
    public void FlatRowsAndLargeHostCountsDoNotRequireAnAllocation()
    {
        // Vision flattens the batch and query dimensions into one channel axis.
        using Tensor matrix = new(new TensorShape(12, 7), DType.F32);
        using Tensor vector = new(new TensorShape(12), DType.F32);
        Assert.Equal(1L, BroadcastAddContract.Validate(matrix, vector, 12, 7));
        using Tensor large = new(new TensorShape(2, 65536, 65536), DType.F32);
        using Tensor rows = new(new TensorShape(2, 65536), DType.F32);
        Assert.Equal(2L, BroadcastAddContract.Validate(large, rows, 65536, 65536));
        Assert.True(large.HostStorageNeverMaterialized);
    }

    [Fact]
    public void WrappedGeometryAndOverlappingStorageAreRejected()
    {
        using Tensor wrapped = new(new TensorShape((1L << 62) + 1, 4), DType.F32);
        using Tensor bias = new(new TensorShape(4), DType.F32);
        Assert.Throws<ArgumentOutOfRangeException>(() => BroadcastAddContract.Validate(wrapped, bias, 4, 1));
        Assert.Throws<ArgumentException>(() => BroadcastAddContract.Validate(bias, bias, 4, 1));
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaChecksBoundsAndAddsDistinctBatchRows()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        CheckInvalid(backend, sharedRow: false);
        CheckRows(backend, DType.F32);
        CheckRows(backend, DType.F16);
        CheckRows(backend, DType.BF16);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanChecksBoundsAndRetainsSharedBiasSupport()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckInvalid(backend, sharedRow: true);
        CheckRows(backend, DType.F32);
        CheckRows(backend, DType.F32, sharedRow: true);
    }

    [VulkanF16DeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanConvertsFloatBiasBeforeAddingToHalf()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckRows(backend, DType.F16, floatBias: true);
    }

    private static void CheckInvalid(IBackend backend, bool sharedRow)
    {
        using Tensor hidden = new(new TensorShape(2, 3, 5), DType.F32);
        using Tensor bias = new(new TensorShape(2, 3), DType.F32);
        foreach (int length in new[] { 1, 3, 4, 5, 7 })
        {
            if (sharedRow && length == 3) continue;
            using Tensor invalid = new(new TensorShape(length), DType.F32);
            Assert.Throws<ArgumentException>(() => backend.BroadcastAdd(hidden, invalid, 3, 5));
        }
        using Tensor wrongType = new(bias.Shape, DType.I8);
        Assert.Throws<ArgumentException>(() => backend.BroadcastAdd(hidden, wrongType, 3, 5));
        if (!sharedRow)
        {
            using Tensor half = new(bias.Shape, DType.F16);
            Assert.Throws<ArgumentException>(() => backend.BroadcastAdd(hidden, half, 3, 5));
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => backend.BroadcastAdd(hidden, bias, 0, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => backend.BroadcastAdd(hidden, bias, 3, -1));
        Assert.Throws<ArgumentException>(() => backend.BroadcastAdd(hidden, bias, 4, 5));
        Assert.Throws<ArgumentException>(() => backend.BroadcastAdd(hidden, bias, 65536, 65536));
        Assert.True(hidden.HostStorageNeverMaterialized);
        Assert.True(bias.HostStorageNeverMaterialized);
    }

    private static void CheckRows(IBackend backend, DType dtype, bool sharedRow = false, bool floatBias = false)
    {
        const int Channels = 3, Spatial = 43;
        using Tensor hidden = new(new TensorShape(2, Channels, Spatial), dtype);
        using Tensor bias = new(new TensorShape(sharedRow ? 1 : 2, Channels), floatBias ? DType.F32 : dtype);
        for (int i = 0; i < bias.ElementCount; i++)
        {
            if (bias.DType == DType.F32) bias.AsSpan<float>()[i] = i + 1;
            else if (dtype == DType.F16) bias.AsSpan<Half>()[i] = (Half)(i + 1);
            else bias.AsSpan<ushort>()[i] = TensorCasts.F32ToBf16Bits(i + 1);
        }
        backend.BroadcastAdd(hidden, bias, Channels, Spatial);
        for (int i = 0; i < hidden.ElementCount; i++)
        {
            float expected = i / Spatial % bias.ElementCount + 1;
            if (dtype == DType.F32) Assert.Equal(expected, hidden.AsReadOnlySpan<float>()[i]);
            else if (dtype == DType.F16) Assert.Equal((Half)expected, hidden.AsReadOnlySpan<Half>()[i]);
            else Assert.Equal(TensorCasts.F32ToBf16Bits(expected), hidden.AsReadOnlySpan<ushort>()[i]);
        }
    }
}
