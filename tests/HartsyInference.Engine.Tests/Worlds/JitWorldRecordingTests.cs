using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Worlds;
using HartsyInference.World.Memory;

namespace HartsyInference.Engine.Tests.Worlds;

public sealed class JitWorldRecordingTests
{
    private static JitWorldRequest Recording(int count = 1)
    {
        double[] pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
        double[] poses = Enumerable.Range(0, 17 * count).SelectMany(_ => pose).ToArray();
        JitWorldControl control = new JitWorldControl(Enumerable.Repeat<IReadOnlyList<JitWorldBox>>([], 17).ToArray());
        return new JitWorldRequest("ref2va", "merged", "A walk", new byte[832 * 480 * 3],
            [new JitWorldTrack("1", "a bicycle")], Enumerable.Repeat(control, count).ToArray(), poses);
    }

    [Fact]
    public void ValidatesAllCameraSamplesAndTrackIdentitiesBeforeOpeningWeights()
    {
        JitWorldRequest item = Recording(3);
        void Validate(JitWorldRequest candidate) => JitWorldRenderer.Validate(candidate, default);
        Validate(item);
        Assert.Throws<ArgumentException>(() => Validate(item with { Tracks = [] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { Tracks = [item.Tracks[0], item.Tracks[0]] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { Tracks = [new JitWorldTrack("1", " ")] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { ReferenceRgb = new byte[832 * 480] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { Blocks = [] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { Blocks = [new JitWorldControl([])] }));
        Assert.Throws<ArgumentException>(() => Validate(item with { CameraToWorld = item.CameraToWorld[16..] }));
        item.CameraToWorld[31 * 16] = double.NaN;
        Assert.Throws<ArgumentException>(() => Validate(item));
    }

    [Fact]
    public async Task ServiceRejectsMissingGeometryAndReleasesLease()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        WorldService service = Assert.IsType<WorldService>(engine.World);
        using IDisposable options = KnobProfile.Create("other-run").With(EngineKnobs.NoAutopromote, false).Push();
        bool published = false;
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            service.RenderJitWorldAsync(Recording(), _ => published = true));
        Assert.False(published);
        Assert.False(EngineKnobs.NoAutopromote.Value);
        Assert.False(service.RunInFlight);
        Assert.Equal(0, service.RunLedger.Outstanding);
    }

    [Fact]
    public async Task CancellationAndInvalidInputLeaveNoRunBehind()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        WorldService service = Assert.IsType<WorldService>(engine.World);
        using CancellationTokenSource cancel = new CancellationTokenSource();
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            service.RenderJitWorldAsync(Recording(), _ => Assert.Fail(), cancel.Token));
        await Assert.ThrowsAsync<ArgumentException>(() =>
            service.RenderJitWorldAsync(Recording() with { Blocks = [] }, _ => Assert.Fail()));
        Assert.False(service.RunInFlight);
        Assert.Equal(0, service.QueuedRuns);
        Assert.Equal(0, service.RunLedger.Outstanding);
    }
}
