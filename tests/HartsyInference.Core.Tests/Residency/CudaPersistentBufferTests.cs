using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Residency;

/// <summary>A sweep retires the allocator tag with the address, independently on each CUDA backend.</summary>
public sealed class CudaPersistentBufferTests(ITestOutputHelper output)
{
    [Fact]
    public void Sweep_ForgetsReleasedAddressOnlyOnItsOwner()
    {
        // Free(0) is a no-op, so this exercises the real sweep without loading a CUDA driver.
        const ulong address = 0;
        using GpuTransferHelper.State owner = new();
        using GpuTransferHelper.State sibling = new();
        owner.CachedPointers.Add(address);
        owner.PersistentBuffers.Add(address);
        sibling.CachedPointers.Add(address);
        sibling.PersistentBuffers.Add(address);

        owner.FreeAllCached();

        Assert.Empty(owner.PersistentBuffers);
        Assert.Contains(address, sibling.PersistentBuffers);
        sibling.FreeAllCached();
        Assert.Empty(sibling.PersistentBuffers);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void RepeatedSweeps_LeaveSiblingWeightResidentAndUsable()
    {
        using CudaBackend owner = GpuDevices.OpenCuda();
        using Tensor weight = new(new TensorShape(4096), DType.F32);
        weight.AsSpan<float>().Fill(2f);
        int devices = Math.Min(CudaContext.GetDeviceCount(), 2);
        for (int ordinal = 0; ordinal < devices; ordinal++)
        {
            using CudaBackend sibling = new(ordinal, Path.Combine(AppContext.BaseDirectory, "Ptx"));
            sibling.PreloadWeights([weight]);
            ulong retained = sibling.TransferState.WeightCache[weight];
            for (int pass = 0; pass < 3; pass++)
            {
                owner.PreloadWeights([weight]);
                ulong released = owner.TransferState.WeightCache[weight];
                Assert.Contains(released, owner.TransferState.PersistentBuffers);
                owner.FreeAllDeviceMemory();
                Assert.False(owner.IsWeightResident(weight));
                Assert.DoesNotContain(released, owner.TransferState.PersistentBuffers);
                Assert.Equal(retained, sibling.TransferState.WeightCache[weight]);
                Assert.Contains(retained, sibling.TransferState.PersistentBuffers);

                using Tensor sum = new(weight.Shape, DType.F32);
                sibling.Add(sum, weight, weight);
                sibling.Sync();
                Assert.All(sum.AsReadOnlySpan<float>().ToArray(), value => Assert.Equal(4f, value));
            }
            sibling.FreeAllDeviceMemory();
            Assert.DoesNotContain(retained, sibling.TransferState.PersistentBuffers);
            output.WriteLine($"Three cuda:0 sweeps preserved the sibling on cuda:{ordinal} until its own sweep.");
        }
    }
}
