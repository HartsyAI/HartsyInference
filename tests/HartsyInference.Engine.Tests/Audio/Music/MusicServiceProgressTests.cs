using System.Collections.Concurrent;
using System.Text.RegularExpressions;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The service's side of progress and the WAV format, with a fake runner in the engine's runner cache: no model, no GPU.</summary>
[Collection(GlobalLogSink.Name)]
public sealed partial class MusicServiceProgressTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("music-progress").FullName;
    private readonly InferenceEngine _engine = new("cpu");

    public void Dispose()
    {
        _engine.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private sealed class FakeRunner(Action<StagedProgress?> run, Action<StagedProgress?>? plan = null) : IMusicRunner
    {
        public static int Calls;

        public int SampleRate => 8000;

        public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            Interlocked.Increment(ref Calls);
            run(progress);
            return MusicAudio.Stereo([0.5f, -0.5f, 2f, float.NaN], [0.25f, 0.25f, 0.25f, 0.25f]);
        }

        public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            plan?.Invoke(progress);
            return new ScorePlanResult { Abc = "X:1" };
        }

        public ScorePlanResult? Budget(MusicRequest request) => null;

        public void Dispose()
        {
        }
    }

    /// <summary>A yue2 spec whose runner is the fake, already resident in the cache so nothing loads.</summary>
    private async Task<ModelSpec> Resident(Action<StagedProgress?> run, Action<StagedProgress?>? plan = null)
    {
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(path, "not a model");
        ModelSpec spec = new() { Requested = "yue2", Modality = Modality.Music, LocalPath = path };
        string key = MusicCatalog.Resolve("yue2").CacheKey(AudioModelSelector.Parse(spec));
        await _engine.AudioRuntime.Music.GetOrLoadAsync(key, _ => Task.FromResult<IMusicRunner>(new FakeRunner(run, plan)), CancellationToken.None);
        return spec;
    }

    private static MusicRequest Request() => new() { Prompt = "[verse]\nla", Genre = "pop", Duration = 10, Yue2Cot = "off" };

    [Fact]
    public async Task TheRunnersTicksReachTheCallerWithTheFamilysStagesAndEndAtOne()
    {
        ModelSpec spec = await Resident(progress =>
        {
            progress!.Report("semantic", 1, 100);
            progress.Report("semantic", 100, 100);
            progress.Report("acoustic", 1, 1);
            progress.Report("decode", 1, 1);
        });
        StagedProgressTests.Collect sink = new();

        await _engine.Music.GenerateAsync(spec, Request(), sink);

        Assert.Equal(["semantic", "semantic", "acoustic", "decode", "decode"], sink.Ticks.Select(t => t.Stage));
        Assert.All(sink.Ticks, t => Assert.Equal(3, t.StageCount));
        Assert.Equal(sink.Ticks.Select(t => t.OverallFraction).Order(), sink.Ticks.Select(t => t.OverallFraction));
        Assert.Equal(1f, sink.Ticks[^1].OverallFraction);
    }

    private static void Chatty(StagedProgress? progress)
    {
        for (int i = 1; i <= 5000; i++)
            progress!.Report("semantic", i, 5000);
        for (int i = 1; i <= 100; i++)
            progress!.Report("acoustic", i, 100);
        progress!.Report("decode", 1, 1);
    }

    private async Task<List<string>> LoggedProgressLines(Func<Task> run)
    {
        ConcurrentQueue<string> lines = new();
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Info && ProgressLine().IsMatch(message))
                lines.Enqueue(message);
        });
        try
        {
            await run();
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
        return [.. lines];
    }

    [GeneratedRegex(@"^\[Audio\]\[Music\] (loading|semantic|acoustic|decode|score)")]
    private static partial Regex ProgressLine();

    [Fact]
    public async Task WithoutACallerSinkEachStageAndEveryTenthPercentIsLoggedAtInfo()
    {
        ModelSpec spec = await Resident(Chatty);

        List<string> lines = await LoggedProgressLines(() => _engine.Music.GenerateAsync(spec, Request()));

        Assert.Contains(lines, l => l.Contains("semantic 1/3: 1/5000"));
        Assert.Contains(lines, l => l.Contains("acoustic 2/3"));
        Assert.Contains(lines, l => l.Contains("decode 3/3") && l.EndsWith("100%"));
        Assert.InRange(lines.Count, 3, 14);
    }

    [Fact]
    public async Task WithACallerSinkNoProgressLineIsLogged()
    {
        ModelSpec spec = await Resident(Chatty);
        StagedProgressTests.Collect sink = new();

        List<string> lines = await LoggedProgressLines(() => _engine.Music.GenerateAsync(spec, Request(), sink));

        Assert.Empty(lines);
        Assert.NotEmpty(sink.Ticks);
    }

    [Fact]
    public async Task ARunThatFailsAfterThousandsOfTicksStillDeliversTheLastPosition()
    {
        ModelSpec spec = await Resident(progress =>
        {
            for (int i = 1; i <= 5000; i++)
                progress!.Report("semantic", i, 10000);
            throw new InvalidOperationException("boom");
        });
        StagedProgressTests.Collect sink = new();

        await Assert.ThrowsAsync<InvalidOperationException>(() => _engine.Music.GenerateAsync(spec, Request(), sink));

        Assert.Equal(5000, sink.Ticks[^1].Step);
    }

    [Fact]
    public async Task AnUndefinedWavFormatIsRefusedByNameBeforeAnyRunnerIsCalled()
    {
        ModelSpec spec = await Resident(_ => { });
        int before = FakeRunner.Calls;

        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(
            () => _engine.Music.GenerateAsync(spec, Request() with { WavFormat = (WavSampleFormat)7 }));

        Assert.Contains("WavFormat", error.Message);
        Assert.Contains("Pcm24", error.Message);
        Assert.Equal(before, FakeRunner.Calls);
    }

    [Fact]
    public async Task TheCheckBeforeADownloadRefusesAnUndefinedWavFormatToo()
    {
        ModelSpec spec = await Resident(_ => { });

        ArgumentException error = Assert.Throws<ArgumentException>(
            () => _engine.Music.Validate(spec, Request() with { WavFormat = (WavSampleFormat)7 }));

        Assert.Contains("WavFormat", error.Message);
    }

    [Fact]
    public async Task APlannedScoreReportsTheScoreStageAndEndsAtOne()
    {
        ModelSpec spec = await Resident(_ => { }, progress =>
        {
            for (int i = 1; i <= 2000; i++)
                progress!.Report("score", i, 2000);
        });
        StagedProgressTests.Collect sink = new();

        await _engine.Music.PlanScoreAsync(spec, Request(), progress: sink);

        Assert.All(sink.Ticks, t => Assert.Equal(("score", 1), (t.Stage, t.StageCount)));
        Assert.Equal(1f, sink.Ticks[^1].OverallFraction);
        Assert.InRange(sink.Ticks.Count, 2, 100);
    }

    [Fact]
    public void AColdScoreRunStartsWithALoadingStage()
    {
        IReadOnlyList<(string Name, double Weight)> cold = MusicService.SymbolicStages(resident: false);

        Assert.Equal(["loading", "score"], cold.Select(s => s.Name));
        StagedProgressTests.AssertWellFormed(cold, StagedProgressTests.Play(cold, 1.0, knownTotal: true));
        Assert.Equal(["score"], MusicService.SymbolicStages(resident: true).Select(s => s.Name));
    }

    [Fact]
    public async Task TheDefaultIsSixteenBitPcmAndLeavesNoNoteInTheResult()
    {
        ModelSpec spec = await Resident(_ => { });

        AudioResult result = await _engine.Music.GenerateAsync(spec, Request());

        Assert.Equal(16, BitConverter.ToInt16(result.Data, 34));
        Assert.False(result.Meta.ContainsKey(MusicService.WavFormatKey));
    }

    [Theory]
    [InlineData(WavSampleFormat.Pcm24, 24, 1, "pcm24")]
    [InlineData(WavSampleFormat.Float32, 32, 3, "float32")]
    public async Task ARequestedWavFormatIsWrittenAndNoted(WavSampleFormat format, int bits, int tag, string note)
    {
        ModelSpec spec = await Resident(_ => { });

        AudioResult result = await _engine.Music.GenerateAsync(spec, Request() with { WavFormat = format });

        Assert.Equal(tag, BitConverter.ToUInt16(result.Data, 20));
        Assert.Equal(bits, BitConverter.ToUInt16(result.Data, 34));
        Assert.Equal(note, result.Meta[MusicService.WavFormatKey]);
        Assert.Equal(2, WavFile.Read(new MemoryStream(result.Data)).Channels.Length);
    }

    [Fact]
    public void TheWavFormatIsNeverReportedAsAnIgnoredInput()
    {
        MusicRequest request = Request() with { WavFormat = WavSampleFormat.Float32 };

        foreach (string name in MusicRecipeRegistry.RegisteredNames)
        {
            IMusicRecipe recipe = MusicRecipeRegistry.Resolve(name)!;
            Assert.DoesNotContain(nameof(MusicRequest.WavFormat), MusicRequestValidator.CheckInputs(name, recipe.Constraints, request));
        }
    }
}
