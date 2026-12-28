using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A pinned call runs outside the generation lock and can outlive the release budget.</summary>
public sealed class AudioLeaseReleaseTests
{
    private const string Key = "blocking-tts";
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(10);
    private static readonly SpeechRequest Request = new() { Text = "Test." };

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public async Task CancelledLiveMusicOpenReleasesOnlyTheUnpublishedSession(bool duringLoad, bool failCleanup)
    {
        const string key = "live";
        using CpuBackend cpu = new();
        AudioRuntime runtime = new();
        using CancellationTokenSource source = new();
        LiveRunner runner = new(source, failCleanup);
        int loads = 0;
        Task<LiveMusicLease> OpenAsync(CancellationToken cancel) =>
            runtime.OpenLeaseAsync<ILiveMusicRunner, LiveMusicLease>(cpu, runtime.LiveMusic, key, async _ =>
            {
                loads++;
                await Task.Yield();
                if (duringLoad) source.Cancel();
                return runner;
            }, loaded => new LiveMusicLease(runtime, key, loaded.Open(cpu, new LiveMusicRequest()), cpu), cancel);

        OperationCanceledException error = await Assert.ThrowsAnyAsync<OperationCanceledException>(() => OpenAsync(source.Token));
        Assert.Equal(source.Token, error.CancellationToken);
        Assert.Equal(duringLoad ? 0 : 1, runner.Opens);
        Assert.Equal(runner.Opens, runner.Closed);
        Assert.False(runtime.LiveMusic.IsPinned(key));
        Assert.Same(runner, runtime.LiveMusic.Resident(key));
        Assert.Equal(0, runner.Disposals);

        using (await OpenAsync(CancellationToken.None).WaitAsync(Timeout))
        {
            Assert.True(runtime.LiveMusic.IsPinned(key));
            Assert.Equal(1, loads);
        }
        Assert.False(runtime.LiveMusic.IsPinned(key));
        runtime.UnloadAll();
        Assert.Equal(runner.Opens, runner.Closed);
        Assert.Equal(1, runner.Disposals);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TimedOutCallKeepsWeightsThroughRepeatedReleaseAndAutomaticallyUnpins(bool observeCancellation)
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new();
        using ManualResetEventSlim finish = new();
        TaskCompletionSource<CancellationToken> started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Weights weights = new();
        Weights replacementWeights = new();
        TtsRunner replacement = new(24000, (_, _) => [0.5f], replacementWeights);
        TtsRunner runner = new(24000, (_, job) =>
        {
            started.SetResult(job.Cancel);
            Assert.True(finish.Wait(Timeout));
            Assert.Equal(0, weights.Disposals);
            if (observeCancellation)
            {
                job.Cancel.ThrowIfCancellationRequested();
            }
            return [0.25f];
        }, weights);
        using SynthesizerLease lease = await OpenAsync(runtime, cpu, runner);
        using SynthesizerLease idle = await OpenAsync(runtime, cpu, runner);
        using CancellationTokenSource caller = new();
        Task<float[]> call = Task.Run(() => lease.Synthesize(Request.Text, Request, caller.Token));
        try
        {
            CancellationToken token = await started.Task.WaitAsync(Timeout);
            runtime.UnloadAll();
            Assert.True(token.IsCancellationRequested);
            Assert.False(caller.IsCancellationRequested);
            Assert.Throws<ObjectDisposedException>(() => idle.Synthesize(Request.Text, Request));
            Assert.Throws<ObjectDisposedException>(() => lease.Synthesize(Request.Text, Request));
            runtime.UnloadAll();
            Assert.True(runtime.Tts.IsPinned(Key));
            Assert.False(runtime.Tts.Unload(Key));
            Assert.False(runtime.Tts.IsResident(Key));
            Assert.True(runtime.HasResidentRunners);
            Assert.Equal(0, weights.Disposals);
            ITtsRunner reloaded = await runtime.Tts.GetOrLoadAsync(Key, _ => Task.FromResult<ITtsRunner>(replacement), CancellationToken.None);
            Assert.Same(replacement, reloaded);
        }
        finally
        {
            finish.Set();
        }
        if (observeCancellation)
        {
            await Assert.ThrowsAsync<ObjectDisposedException>(() => call.WaitAsync(Timeout));
        }
        else
        {
            Assert.Equal(0.25f, Assert.Single(await call.WaitAsync(Timeout)));
        }
        Assert.False(runtime.Tts.IsPinned(Key));
        Assert.Equal(1, weights.Disposals);
        Assert.Same(replacement, runtime.Tts.Resident(Key));
        Assert.Equal(0, replacementWeights.Disposals);
        runtime.UnloadAll();
        Assert.False(runtime.HasResidentRunners);
        Assert.Equal(1, weights.Disposals);
        Assert.Equal(1, replacementWeights.Disposals);
    }

    [Fact]
    public async Task ReentrantReleaseWaitsForBothLeasesOnTheSameRunner()
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new();
        Weights weights = new();
        SynthesizerLease? nested = null;
        TtsRunner runner = new(24000, (_, job) =>
        {
            if (job.Text == "outer")
            {
                nested!.Synthesize("inner", Request);
            }
            else
            {
                runtime.UnloadAll();
            }
            Assert.True(job.Cancel.IsCancellationRequested);
            Assert.True(runtime.Tts.IsPinned(Key));
            Assert.False(runtime.Tts.IsResident(Key));
            Assert.Equal(0, weights.Disposals);
            return [0.25f];
        }, weights);
        using SynthesizerLease first = await OpenAsync(runtime, cpu, runner);
        using SynthesizerLease second = await OpenAsync(runtime, cpu, runner);
        nested = second;
        first.Synthesize("outer", Request);
        Assert.Equal(1, weights.Disposals);
        Assert.False(runtime.HasResidentRunners);
        Assert.False(runtime.Tts.IsPinned(Key));
    }

    private static Task<SynthesizerLease> OpenAsync(AudioRuntime runtime, CpuBackend cpu, ITtsRunner runner) =>
        runtime.OpenLeaseAsync(cpu, runtime.Tts, Key, _ => Task.FromResult(runner),
            loaded => new SynthesizerLease(runtime, Key, loaded, cpu, weightsVoice: null), CancellationToken.None);

    private sealed class LiveRunner(CancellationTokenSource source, bool failCleanup) : ILiveMusicRunner
    {
        public int Opens { get; private set; }
        public int Closed { get; private set; }
        public int Disposals { get; private set; }

        public ILiveMusicSession Open(IBackend backend, LiveMusicRequest request)
        {
            Opens++;
            bool rejected = !source.IsCancellationRequested;
            if (rejected) source.Cancel();
            return new Session(() =>
            {
                Closed++;
                if (rejected && failCleanup) throw new InvalidOperationException("Session cleanup failed.");
            });
        }

        public void Dispose() => Disposals++;
    }

    private sealed class Session(Action closed) : ILiveMusicSession
    {
        public int SampleRate => 48000;
        public int Channels => 2;
        public int FrameSamples => 1920;
        public long FramesGenerated => 0;

        public IReadOnlyList<int> SetStyle(string prompt) => throw new NotSupportedException();

        public void SetStyleTokens(IReadOnlyList<int>? tokens) => throw new NotSupportedException();

        public void SetSampling(float temperature, int topK) => throw new NotSupportedException();

        public void Generate(int frames, Span<float> audio) => throw new NotSupportedException();

        public void Dispose() => closed();
    }

    private sealed class Weights : IDisposable
    {
        private int _disposals;

        internal int Disposals => Volatile.Read(ref _disposals);

        public void Dispose() => Interlocked.Increment(ref _disposals);
    }
}
