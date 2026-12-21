using HartsyInference.Engine.Audio;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>The current bound on resident audio runners, stated as a test: the cache has no count limit. Two runners with different LoRA sets stay
/// resident together until a sweep (memory pressure or a retry) drops every key but the one kept. Host RAM is not part of that sweep's footprint gate;
/// that gap is a named follow-up in the YuE2 part 4 PR.</summary>
public sealed class AudioRunnerCacheResidencyTests
{
    private sealed class FakeRunner : IDisposable
    {
        public bool Disposed { get; private set; }

        public void Dispose() => Disposed = true;
    }

    [Fact]
    public async Task TwoLoraKeysStayResidentUntilASweepDropsTheOthers()
    {
        AudioRunnerCache<FakeRunner> cache = new("music");

        FakeRunner first = await cache.GetOrLoadAsync("yue2|lora=a", _ => Task.FromResult(new FakeRunner()), CancellationToken.None);
        FakeRunner second = await cache.GetOrLoadAsync("yue2|lora=b", _ => Task.FromResult(new FakeRunner()), CancellationToken.None);

        Assert.Equal(2, cache.ResidentKeys.Count);
        Assert.False(first.Disposed);
        Assert.False(second.Disposed);

        IReadOnlyList<string> dropped = cache.UnloadAllExcept("yue2|lora=b");

        Assert.Equal(["yue2|lora=a"], dropped);
        Assert.True(first.Disposed);
        Assert.False(second.Disposed);
    }

    /// <summary>A hook that fails before the runner is disposed must not keep the runner's memory: the runner is disposed anyway, the entry is gone,
    /// and the drop still reports that it happened.</summary>
    [Fact]
    public async Task AFailingUnloadHookStillDisposesTheRunner()
    {
        AudioRunnerCache<FakeRunner> cache = new("music");
        FakeRunner runner = await cache.GetOrLoadAsync("yue2|lora=a", _ => Task.FromResult(new FakeRunner()), CancellationToken.None);

        bool dropped = cache.Unload("yue2|lora=a", _ => throw new InvalidOperationException("free failed"));

        Assert.True(dropped);
        Assert.True(runner.Disposed);
        Assert.False(cache.IsResident("yue2|lora=a"));
    }
}
