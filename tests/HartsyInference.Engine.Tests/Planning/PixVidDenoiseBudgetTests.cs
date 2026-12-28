using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class PixVidDenoiseBudgetTests
{
    [Fact]
    public void ACapCountsPreparedWeightsButFreeMemoryOnlyNeedsMissingUploadsAndExtraWorkspace()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, PixVidMemoryTests.EncoderBackend>();
        PixVidMemoryTests.EncoderBackend device = (PixVidMemoryTests.EncoderBackend)backend;
        using Tensor resident = new(new TensorShape(4), DType.F32);
        using Tensor missing = new(resident.Shape, DType.F32);
        device.Resident = resident;
        string key = backend.DeviceKey;
        using MemoryReservation gate = MemoryReservation.Acquire([new(key, 32, 100)]);
        using MemoryReservation other = MemoryReservation.Acquire([new(key, 7, 100)]);
        MemoryPolicy cap = new() { VramLimit = "96", VramReserve = "8" };
        (MemoryReservation Claim, long Workspace, long Missing) Reserve(MemoryPolicy policy, CancellationToken cancel = default) =>
            PixVidRecipePipeline.ReserveDenoise(backend, [resident, missing], policy, 32, 64, 128, 8, cancel);

        device.Free = 1L << 30;
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => Reserve(cap with { VramLimit = "95" }));
        Assert.Equal(96, refusal.RequestedBytes);
        Assert.False(InferenceEngine.NeedsVramCleanup(refusal));
        (MemoryReservation Claim, long Workspace, long Missing) roomy = Reserve(cap);
        using (roomy.Claim) Assert.Equal(64, roomy.Workspace);
        device.Free = 8 + 7 + 16 + 64;
        (MemoryReservation Claim, long Workspace, long Missing) exact = Reserve(cap with { VramLimit = null });
        using (exact.Claim)
        {
            Assert.Equal(64, exact.Workspace);
            Assert.Equal(16, exact.Missing);
            Assert.Equal(0, MemoryReservation.Available(key, 87));
            exact.Claim.Materialized(key, exact.Missing);
            Assert.Equal(16, MemoryReservation.Available(key, 87));
        }
        device.Free--;
        Assert.Throws<OutOfVramException>(() => Reserve(cap));
        device.Free = null;
        Assert.Throws<NotSupportedException>(() => Reserve(cap));
        Assert.Throws<OperationCanceledException>(() => Reserve(cap, new CancellationToken(true)));
        Assert.Equal(61, MemoryReservation.Available(key, 100));
    }
}
