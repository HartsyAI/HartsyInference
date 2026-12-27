using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>CPU MusicGen checkpoint ownership and self-attention admission, with synthetic headers and a fake runner.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicGenAdmissionTests
{
    private static readonly ModelSpec Spec = new() { Requested = "musicgen:small", Modality = Modality.Music };
    private static readonly MusicRequest Work = new() { Prompt = "test", Duration = 1, CfgScale = 1 };
    private static readonly HostMemoryReading Plenty = new(8L << 30, 4L << 30, 4L << 30);
    private static readonly MusicGenHostProfile Profile = new(4000, 200, []);
    private const long OneRow = 2L * sizeof(float) * 24 * 1024;
    private const long Cache = 53 * OneRow;

    private sealed class ReleaseProbe(bool fail = false) : IDisposable
    {
        internal int Count { get; private set; }

        public void Dispose()
        {
            Count++;
            if (fail) throw new InvalidOperationException("injected runner cleanup failure");
        }
    }

    private sealed class FailAllocation(int ordinal) : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private int _count;
        internal HashSet<Tensor> Live { get; } = [];
        internal bool FailNextRelease { get; set; }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            if (++_count == ordinal) throw new OutOfMemoryException("injected cache failure");
            Live.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor) { }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId != _thread || !Live.Remove(tensor)) return;
            if (FailNextRelease)
            {
                FailNextRelease = false;
                throw new InvalidOperationException("injected cleanup failure");
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedFixedBuffersPreserveTheAllocationErrorAndCanRetry(bool failCleanup)
    {
        using MusicGenDecoder decoder = new(MusicGenConfig.Small);
        FailAllocation probe = new(4) { FailNextRelease = failCleanup };
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try
        {
            OutOfMemoryException failure = Assert.Throws<OutOfMemoryException>(() => decoder.EnsureGraphBuffers(1));
            Assert.Equal("injected cache failure", failure.Message);
            Assert.Empty(probe.Live);
            decoder.EnsureGraphBuffers(1);
            Assert.Equal(1 + decoder.Config.NumCodebooks, probe.Live.Count);
            decoder.ReleaseGraphBuffers();
            Assert.Empty(probe.Live);
        }
        finally
        {
            Tensor.LifetimeProbe = null;
        }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(6)]
    public void PartialKvCreationUnwindsEveryCompletedTensor(int failure)
    {
        FailAllocation probe = new(failure);
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try
        {
            Assert.Throws<OutOfMemoryException>(() => new MusicGenKvCache(1, 3, 2, 4, 4));
            Assert.Empty(probe.Live);
        }
        finally
        {
            Tensor.LifetimeProbe = null;
        }
    }

    private static Dictionary<string, TensorShape> Shapes()
    {
        Dictionary<string, TensorShape> shapes = new()
        {
            ["decoder.model.decoder.layer_norm.weight"] = new(1024),
            ["decoder.model.decoder.layers.23.self_attn.q_proj.weight"] = new(1024, 1024),
            ["text_encoder.encoder.final_layer_norm.weight"] = new(768),
        };
        foreach (string stack in new[] { "encoder", "decoder" })
        {
            string root = "audio_encoder." + stack + ".layers.";
            shapes[root + "0.conv.weight"] = new(1, 1, 1);
            shapes[root + "15.conv.weight"] = new(1, 1, 1);
            foreach (int index in new[] { 3, 6, 9, 12 })
            {
                shapes[root + index + ".conv.weight_g"] = new(2, 1, 1);
                shapes[root + index + ".conv.weight_v"] = new(2, 1, 3);
                int block = stack == "encoder" ? index - 2 : index + 1;
                shapes[root + block + ".block.1.conv.weight"] = new(1, 1, 1);
                shapes[root + block + ".block.3.conv.weight"] = new(1, 1, 1);
            }
        }
        return shapes;
    }

    [Fact]
    public void OneMappingIncludesAllComponentsAndOnlyNormalizedConvolutionsMakeCopies()
    {
        Dictionary<string, TensorShape> shapes = Shapes();
        MusicGenHostProfile profile = Assert.IsType<MusicGenHostProfile>(MusicGenHostProfile.Read(shapes, s => (DType.F32, s)));
        Assert.Equal(shapes.Values.Sum(shape => shape.ElementCount) * sizeof(float), profile.MappedBytes);
        Assert.Equal(8 * 6 * sizeof(float), profile.FusedBytes);
        Assert.Contains("decoder.model.3.convtr.convtr", profile.Fusions);
        Assert.Null(MusicGenHostProfile.Read(shapes, s => (DType.F16, s)));
        shapes.Remove("audio_encoder.decoder.layers.3.conv.weight_g");
        Assert.Null(MusicGenHostProfile.Read(shapes, s => (DType.F32, s)));
        shapes = Shapes();
        shapes["decoder.model.decoder.layer_norm.weight"] = new(1536);
        Assert.Null(MusicGenHostProfile.Read(shapes, s => (DType.F32, s)));
    }

    [Fact]
    public void PartialFusionFailureReleasesOnlyNewWeights()
    {
        const string prefix = "decoder.model.3.convtr.convtr";
        MusicGenHostProfile profile = new(8, 4, [prefix, "missing"]);
        using Tensor g = new(new TensorShape(1), DType.F32);
        using Tensor v = new(new TensorShape(1, 1, 1), DType.F32);
        g.AsSpan<float>()[0] = 2;
        v.AsSpan<float>()[0] = 4;
        Dictionary<string, Tensor> weights = new() { [prefix + ".weight_g"] = g, [prefix + ".weight_v"] = v };
        List<IDisposable> released = [];
        LoadScope.Freed.Value = released.Add;
        try
        {
            using LoadScope owner = new();
            Assert.Throws<KeyNotFoundException>(() => profile.PrepareCodec(weights, owner));
            Assert.Equal(2f, weights[prefix + ".weight"].AsSpan<float>()[0], 5);
        }
        finally
        {
            LoadScope.Freed.Value = null;
        }
        Assert.Same(weights[prefix + ".weight"], Assert.Single(released));
        Assert.Equal(4f, v.AsSpan<float>()[0]);
        Assert.Equal(2f, g.AsSpan<float>()[0]);
    }

    [Theory]
    [InlineData(0.5, 1, 53, 1)]
    [InlineData(1.25, 3, 65, 2)]
    [InlineData(30, 1.2, 1503, 2)]
    public void GeometryTracksTheDelayedGridAndGuidanceBatch(double seconds, double guidance, int capacity, int batch)
    {
        MusicRequest request = Work with { Duration = seconds, CfgScale = guidance };
        MemoryFit fit = Profile.Preview(request, Plenty, new(), VramTier.Auto, cached: false, assumed: false);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        MusicWorkspaceBudget music = fit.Host!.Music!;
        Assert.Equal(capacity, music.Capacity);
        Assert.Equal(batch, music.Batch);
        Assert.Equal(OneRow * capacity * batch, music.WorkspaceBytes);
        Assert.Equal(Profile.FusedBytes, fit.Host.Load!.RequiredBytes);
        Assert.Equal(Profile.FusedBytes + music.WorkspaceBytes, music.RequiredBytes);
        Assert.Equal(music.WorkspaceBytes, Assert.Single(fit.Estimate!.Phases).ActivationBytes);
    }

    [Fact]
    public async Task PreviewAndExecutionRejectAnImpossibleCapBeforeCacheMutation()
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        engine.MusicInternal.MusicGenInventoryReader = () => Profile;
        engine.MusicInternal.RunnerLoader = (_, _, _, _) => throw new InvalidOperationException("Unexpected load");
        MemoryPolicy limit = new() { RamLimit = Cache.ToString(System.Globalization.CultureInfo.InvariantCulture) };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1, CfgScale = 1, Memory = limit });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Music.GenerateAsync(Spec, Work with { Memory = limit }));
        Assert.Equal(fit.Reason, error.Message);
        Assert.Equal(Cache + Profile.FusedBytes, error.RequiredBytes);
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec, Work with { Memory = new() { RamLimit = "1GiB" } }));
        Assert.False(engine.AudioRuntime.HasResidentRunners);
    }

    [Fact]
    public async Task ColdClaimRetiresOnlyFusionsAndWarmUsesTheRunnersInventory()
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        engine.MusicInternal.MusicGenInventoryReader = () => Profile;
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1));
        Assert.True(preview.Host!.Music!.AssumedDefaults);
        Assert.Equal(503, preview.Host.Music.Capacity);
        Assert.Equal(2, preview.Host.Music.Batch);
        (long host, long commit) = MemoryReservation.PendingHost();
        int loads = 0;
        engine.MusicInternal.RunnerLoader = (_, context, _, _) =>
        {
            loads++;
            context.BeforeMusicGenLoad!(Profile);
            long cold = Cache + Profile.FusedBytes;
            Assert.Equal((host + cold, commit + cold), MemoryReservation.PendingHost());
            MusicRunner runner = new(8000, (_, _, _, _) =>
            {
                Assert.Equal((host + Cache, commit + Cache), MemoryReservation.PendingHost());
                return MusicAudio.Mono([0.25f, -0.25f]);
            }) { MusicGenInventory = Profile };
            return Task.FromResult<IMusicRunner>(runner);
        };
        await engine.Music.GenerateAsync(Spec, Work);
        engine.MusicInternal.MusicGenInventoryReader = () => throw new InvalidOperationException("Unexpected reread");
        MemoryFit warm = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1, CfgScale = 1 });
        Assert.True(warm.Host!.Music!.Cached);
        Assert.Equal(Cache, warm.Host.Music.RequiredBytes);
        Assert.Equal(0, warm.Host.Load!.RequiredBytes);
        MusicRequest unload = Work with { Memory = new() { Retention = "unload", RamReserve = "0" } };
        engine.HostMemoryProbe = () => Plenty with { AvailableCommitBytes = Cache - 1 };
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Music.GenerateAsync(Spec, unload));
        Assert.Equal(Cache, refusal.RequiredBytes);
        Assert.True(engine.AudioRuntime.HasResidentRunners);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());

        engine.HostMemoryProbe = () => Plenty;
        await engine.Music.GenerateAsync(Spec, unload);
        Assert.Equal(1, loads);
        Assert.False(engine.AudioRuntime.HasResidentRunners);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CancellationAfterColdAdmissionReleasesRamAndCommit(bool completedLoad)
    {
        using CancellationTokenSource stop = new();
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        (long host, long commit) = MemoryReservation.PendingHost();
        ReleaseProbe released = new();
        engine.MusicInternal.RunnerLoader = (_, context, _, cancel) =>
        {
            context.BeforeMusicGenLoad!(Profile);
            stop.Cancel();
            if (!completedLoad) return Task.FromCanceled<IMusicRunner>(cancel);
            return Task.FromResult<IMusicRunner>(new MusicRunner(8000, (_, _, _, _) => throw new InvalidOperationException("Unexpected synthesis"),
                released) { MusicGenInventory = Profile });
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Music.GenerateAsync(Spec, Work, cancel: stop.Token));
        Assert.Equal(completedLoad ? 1 : 0, released.Count);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.False(engine.AudioRuntime.HasResidentRunners);
    }

    [Theory]
    [InlineData(true, null)]
    [InlineData(false, null)]
    [InlineData(true, "keep")]
    [InlineData(false, "unload")]
    public async Task FreshPressureAfterLoadingRefusesBeforeSynthesisAndReleasesTheLease(bool ram, string? retention)
    {
        int readings = 0;
        using InferenceEngine engine = new("cpu")
        {
            HostMemoryProbe = () => ++readings == 1 ? Plenty :
                new HostMemoryReading(Plenty.TotalBytes, ram ? 0 : Plenty.AvailableBytes, ram ? Plenty.AvailableCommitBytes : 0),
        };
        (long host, long commit) = MemoryReservation.PendingHost();
        ReleaseProbe released = new(fail: retention == "keep");
        engine.MusicInternal.RunnerLoader = (_, context, _, _) =>
        {
            context.BeforeMusicGenLoad!(Profile);
            MusicRunner runner = new(8000, (_, _, _, _) => throw new InvalidOperationException("Unexpected synthesis"), released)
            {
                MusicGenInventory = Profile,
            };
            return Task.FromResult<IMusicRunner>(runner);
        };
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Music.GenerateAsync(Spec, retention is null ? Work : Work with { Memory = new() { Retention = retention } }));
        Assert.Equal(Cache, error.RequiredBytes);
        Assert.Equal(1, released.Count);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.False(engine.AudioRuntime.HasResidentRunners);
    }
}
