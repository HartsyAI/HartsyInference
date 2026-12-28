using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

[Trait("Category", "SyntheticSmoke")]
[Collection(GlobalKnobStore.Name)]
public sealed class SeedVr2PhaseReleaseTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void FailedUploadsAndForwardsFreeOnlyTheCurrentPhaseAndPermitRetry(bool dit, bool failUpload)
    {
        using ResidencyRecorder device = ResidencyRecorder.Create();
        using Tensor unrelated = Marker();
        using Tensor weight = Marker();
        // The first tensor in a partial upload has already reached the device.
        device.Backend.PreloadWeights(failUpload ? [unrelated, weight] : [unrelated]);
        InvalidOperationException first = new("injected phase failure");
        if (failUpload)
            device.OnCall = call => { if (call.Kind == "preload") throw first; };
        BlockStreamingOptions? stream = dit ? new()
        {
            Backend = device.Backend, Denoiser = new Denoiser(weight), ModelName = "fixture", HeadroomBytes = 0,
            Mode = LowVramMode.ForceOff,
        } : null;
        using TensorFaultProbe probe = new();
        using (SeedVr2RestorePipeline.ChunkResources phase = new(device.Backend))
        {
            phase.Own(Marker());
            bool entered = false;
            Assert.Same(first, Assert.Throws<InvalidOperationException>(() =>
                phase.Run<int>(() => [weight], () => { entered = true; throw first; }, stream)));
            Assert.Equal(!failUpload, entered);
        }
        Assert.Empty(probe.Leaks());
        Assert.Same(unrelated, Assert.Single(device.Held));
        Assert.Equal(1, device.Trims);
        device.OnCall = null;
        using (SeedVr2RestorePipeline.ChunkResources retry = new(device.Backend))
        {
            Tensor output = retry.Run(() => [weight], () => retry.Own(Marker()), stream);
            retry.Release(output);
        }
        Assert.Empty(probe.Leaks());
        Assert.Same(unrelated, Assert.Single(device.Held));
        Assert.Equal(2, device.Trims);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SynchronizationAndReleaseErrorsCannotMaskTheEarlierFailure(bool failForward)
    {
        using ResidencyRecorder device = ResidencyRecorder.Create();
        using Tensor weight = Marker();
        IBackend sync = DispatchProxy.Create<IBackend, FailedSync>();
        FailedSync hook = (FailedSync)(object)sync;
        IBackend backend = ForwardingBackend.Create(device.Backend, intercept: sync,
            intercepted: new HashSet<string> { nameof(IBackend.Sync) });
        bool freeAttempted = false;
        device.OnCall = call =>
        {
            if (call.Kind != "free") return;
            freeAttempted = true;
            throw new InvalidOperationException("release failed");
        };
        InvalidOperationException forward = new("forward failed");
        using TensorFaultProbe probe = new();
        using (SeedVr2RestorePipeline.ChunkResources phase = new(backend))
        {
            Assert.Same(failForward ? forward : hook.Error, Assert.Throws<InvalidOperationException>(() =>
                phase.Run(() => [weight], () => failForward ? throw forward : phase.Own((Marker(), Marker())))));
        }
        Assert.Equal(1, hook.Attempts);
        Assert.True(freeAttempted);
        Assert.Equal(1, device.Trims);
        Assert.Equal(failForward ? 0 : 2, probe.Created.Count);
        Assert.Empty(probe.Leaks());
    }

    private static Tensor Marker() => new(new TensorShape(1), DType.F32);

    private sealed class Denoiser(Tensor weight) : IStreamableDenoiser
    {
        public int BlockCount => 0;
        public Action<int>? BeforeBlockForward { get; set; }
        public IStreamingBlock GetBlock(int idx) => throw new ArgumentOutOfRangeException(nameof(idx));
        public IEnumerable<Tensor> EnumerateSharedWeights() => [weight];
    }

    /// <summary>Only Sync is intercepted. The recorder handles weight calls and trimming.</summary>
    public class FailedSync : DispatchProxy
    {
        internal InvalidOperationException Error { get; } = new("sync failed");
        internal int Attempts { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            Attempts++;
            throw Error;
        }
    }
}
