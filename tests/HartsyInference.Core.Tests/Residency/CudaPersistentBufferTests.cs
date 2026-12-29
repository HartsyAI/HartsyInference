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
        // Model two registrations without opening or disposing native resources on a driverless host.
        const ulong address = 0x1000;
        GpuTransferHelper.State owner = new() { SynchronousFrees = true };
        GpuTransferHelper.State sibling = new();
        owner.PersistentBuffers.Add(address);
        sibling.PersistentBuffers.Add(address);

        Assert.True(owner.RetireForSynchronousFree(address));
        Assert.Empty(owner.PersistentBuffers);
        owner.SynchronousFrees = false;
        Assert.False(owner.RetireForSynchronousFree(address));
        Assert.Contains(address, sibling.PersistentBuffers);
        Assert.True(sibling.RetireForSynchronousFree(address));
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
