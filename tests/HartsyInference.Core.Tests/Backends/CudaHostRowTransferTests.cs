using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Exercise failed upload completion without loading a CUDA driver.</summary>
public sealed class CudaHostRowTransferTests
{
    [Fact]
    public void SuccessfulUploadReturnsTheTokenWithoutSynchronizing()
    {
        CudaHostRowTransfer.UploadFence fence = new(23, stream => stream + 1, _ => Assert.Fail("Unexpected stream wait."));
        Assert.Equal((nint)24, fence.AfterCopy().Handle);
        fence.DrainIfNeeded();
    }

    [Fact]
    public void EventFailureDrainsTheUploadStreamBeforeReturningTheError()
    {
        CudaException failure = new(2, "Failed to record upload completion.");
        List<nint> waits = [];
        CudaHostRowTransfer.UploadFence fence = new(23, _ => throw failure, waits.Add);
        Assert.Same(failure, Assert.Throws<CudaException>(() => fence.AfterCopy()));
        Assert.Equal((nint)23, Assert.Single(waits));
        fence.DrainIfNeeded();
        Assert.Single(waits);
    }

    [Fact]
    public void FailedDrainMustSucceedBeforeTeardownCanFreePinnedRows()
    {
        CudaException failure = new(2, "Failed to create event.");
        CudaException drainFailure = new(700, "Stream wait failed.");
        int waits = 0;
        CudaHostRowTransfer.UploadFence fence = new(23, _ => throw failure, stream =>
        {
            Assert.Equal((nint)23, stream);
            if (++waits < 3) throw drainFailure;
        });
        AggregateException error = Assert.Throws<AggregateException>(() => fence.AfterCopy());
        Assert.Equal(new Exception[] { failure, drainFailure }, error.InnerExceptions);
        Assert.Same(drainFailure, Assert.Throws<CudaException>(fence.DrainIfNeeded));
        fence.DrainIfNeeded();
        fence.DrainIfNeeded();
        Assert.Equal(3, waits);
    }
}
