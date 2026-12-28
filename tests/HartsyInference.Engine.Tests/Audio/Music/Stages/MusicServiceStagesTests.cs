using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music.Stages;

/// <summary>The service's side of saving and resuming stages, with a fake runner in the engine's runner cache: no model, no GPU. The request is read, matched to its bundle and refused or
/// reported before the runner is asked for anything.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicServiceStagesTests : IDisposable
{
    private static readonly CheckpointIdentity FakeCheckpoint = new("fake.safetensors", 10, new string('b', 64));

    private readonly string _folder = Directory.CreateTempSubdirectory("music-stages").FullName;
    private readonly InferenceEngine _engine = new("cpu");

    public void Dispose()
    {
        Directory.Delete(_folder, recursive: true);
    }

    /// <summary>A runner that makes four codec frames and records what it was asked.</summary>
    private sealed class FakeRunner(CheckpointIdentity identity) : IMusicRunner
    {
        public MusicRequest? Last { get; private set; }

        public int SampleRate => 8000;

        public CheckpointIdentity? StageIdentity => identity;

        public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            Last = request;
            foreach (string stage in Yue2StageSchema.RunStages(request.Resume?.Stage ?? "semantic")) progress?.Report(stage, 1, 1);
            StageOutputs? stages = request.SaveStages ? Outputs() : null;
            return MusicAudio.Stereo([0.1f, 0.2f], [0.1f, 0.2f]) with { Stages = stages };
        }

        public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
            => new() { Abc = "X:1\n", Outputs = request.SaveStages ? Yue2StageSchema.ToOutputs(new Yue2Stages { ScoreText = "X:1\n", ScoreIds = [1, 2] }, 64) : null };

        public ScorePlanResult? Budget(MusicRequest request) => null;

        public void Dispose()
        {
        }
    }

    private static StageOutputs Outputs() => Yue2StageSchema.ToOutputs(new Yue2Stages
    {
        ScoreText = "X:1\n", ScoreIds = [1, 2], Codec = [3, 4, 5, 6], Latents = [.. Enumerable.Range(0, 4 * 64).Select(i => i * 0.001f)], BudgetSeconds = 1,
    }, 64);

    private async Task<(ModelSpec Spec, FakeRunner Runner)> Resident(CheckpointIdentity? identity = null, string family = "yue2")
    {
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(path, "not a model");
        ModelSpec spec = new() { Requested = family, Modality = Modality.Music, LocalPath = path };
        string key = MusicCatalog.Resolve(family).CacheKey(AudioModelSelector.Parse(spec));
        FakeRunner runner = new(identity ?? FakeCheckpoint);
        await _engine.AudioRuntime.Music.GetOrLoadAsync(key, _ => Task.FromResult<IMusicRunner>(runner), CancellationToken.None);
        return (spec, runner);
    }

    private static MusicRequest Request() => new() { Prompt = "[verse]\nla", Genre = "pop", Duration = 10, Yue2Cot = "full", Seed = 4, Temperature = 0.9 };

    private async Task<byte[]> SavedBundle(ModelSpec spec)
    {
        AudioResult saved = await _engine.Music.GenerateAsync(spec, Request() with { SaveStages = true });
        return saved.StageBundle!;
    }

    [Fact]
    public async Task ARunThatSavesStagesReturnsABundleOfTheRequestAsItRan()
    {
        (ModelSpec spec, _) = await Resident();

        AudioResult result = await _engine.Music.GenerateAsync(spec, Request() with { SaveStages = true });

        Assert.NotNull(result.StageBundle);
        StageBundleInfo info = StageBundleInfo.Read(result.StageBundle);
        Assert.Equal("yue2", info.Family);
        Assert.Equal(["score", "semantic", "acoustic"], info.Stages);
        Assert.Equal(["semantic", "acoustic", "decode"], info.ResumeStages);
        Assert.Equal("[verse]\nla", info.Request["Prompt"]);
        Assert.Equal("4", info.Request["Seed"]);
        // The recipe's defaults are in it: the request as it ran, not as it was typed.
        Assert.True(info.Request.ContainsKey("CfgScale") || info.Request.ContainsKey("Temperature"));
        Assert.Contains("fake.safetensors", info.Checkpoint);
    }

    [Fact]
    public async Task ARunThatSavesNothingChangesNoNoteAndReturnsNoBundle()
    {
        (ModelSpec spec, _) = await Resident();

        AudioResult result = await _engine.Music.GenerateAsync(spec, Request());

        Assert.Null(result.StageBundle);
        Assert.DoesNotContain(result.Meta.Keys, key => key.StartsWith("resume", StringComparison.Ordinal));
        Assert.Equal(["channels", "model", "seed"], result.Meta.Keys.Order());
    }

    [Fact]
    public async Task AResumeTakesWhatItLeavesOutFromTheBundleAndStartsAfterTheLastStageItHolds()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        AudioResult result = await _engine.Music.GenerateAsync(spec, new MusicRequest
        {
            Prompt = "", Seed = 4, ResumeFrom = bundle, Memory = new() { Retention = "unload" },
        });

        Assert.Equal("decode", runner.Last!.Resume!.Stage);
        Assert.Equal("unload", runner.Last.Memory!.Retention);
        Assert.Equal("[verse]\nla", runner.Last.Prompt);
        Assert.Equal("pop", runner.Last.Genre);
        Assert.Equal("decode", result.Meta["resumedFrom"]);
        Assert.False(result.Meta.ContainsKey("resumeChanges"));
        Assert.False(result.Meta.ContainsKey("resumeWarnings"));
        Assert.Null(result.StageBundle);
    }

    [Fact]
    public async Task AResumeAtAStageReportsWhatItChangedWhereItIsReadAndWhatItIgnoredWhereItIsNot()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        AudioResult atSemantic = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle, ResumeStage = "semantic", Temperature = 0.3 });
        AudioResult atDecode = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle, ResumeStage = "decode", Temperature = 0.3, InferSteps = 7 });

        Assert.Equal("Temperature", atSemantic.Meta["resumeChanges"]);
        Assert.False(atSemantic.Meta.ContainsKey("ignoredInputs"));
        Assert.Equal(0.3, runner.Last!.Temperature);
        Assert.False(atDecode.Meta.ContainsKey("resumeChanges"));
        Assert.Equal(["InferSteps", "Temperature"], atDecode.Meta["ignoredInputs"].Split(",").Order());
    }

    [Fact]
    public async Task ASeedThatDiffersIsAChangeAtTheAcousticStageAndIgnoredAtTheDecodeStage()
    {
        (ModelSpec spec, _) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        AudioResult acoustic = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 99, ResumeFrom = bundle, ResumeStage = "acoustic" });
        AudioResult decode = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 99, ResumeFrom = bundle, ResumeStage = "decode" });

        Assert.Equal("Seed", acoustic.Meta["resumeChanges"]);
        Assert.Equal("Seed", decode.Meta["ignoredInputs"]);
    }

    [Fact]
    public async Task AChangedStepCountAtTheSemanticStageIsReadByTheAcousticStageAndSavedWithTheBundle()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        AudioResult atSemantic = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle, ResumeStage = "semantic", InferSteps = 7, SaveStages = true });

        Assert.Equal("InferSteps", atSemantic.Meta["resumeChanges"]);
        Assert.False(atSemantic.Meta.ContainsKey("ignoredInputs"));
        Assert.Equal(7, runner.Last!.InferSteps);
        Assert.Equal("7", StageBundleInfo.Read(atSemantic.StageBundle!).Request["InferSteps"]);
    }

    [Fact]
    public async Task AResumeWithNoSeedSamplesWithTheBundlesSeedAndANewSongWithNoneSamplesWithZero()
    {
        Assert.Null(new MusicRequest { Prompt = "" }.Seed);
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        AudioResult resumed = await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", ResumeFrom = bundle, ResumeStage = "acoustic", SaveStages = true });

        Assert.Equal(4, runner.Last!.Seed);
        Assert.False(resumed.Meta.ContainsKey("ignoredInputs"));
        Assert.Equal("4", StageBundleInfo.Read(resumed.StageBundle!).Request["Seed"]);

        AudioResult fresh = await _engine.Music.GenerateAsync(spec, Request() with { Seed = null, SaveStages = true });

        Assert.Null(runner.Last!.Seed);
        Assert.Equal("0", StageBundleInfo.Read(fresh.StageBundle!).Request["Seed"]);
    }

    [Fact]
    public async Task ALyricsChangeThatTheStageCannotApplyIsRefusedAndNamesTheStageThatCan()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => _engine.Music.GenerateAsync(spec,
            new MusicRequest { Prompt = "[verse]\nsomething else", Seed = 4, ResumeFrom = bundle, ResumeStage = "acoustic" }));

        Assert.Contains("Prompt", error.Message);
        Assert.Contains("'semantic'", error.Message);
        Assert.Null(runner.Last?.Resume);
        // At the stage that reads the lyrics the same change is allowed.
        await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "[verse]\nsomething else", Seed = 4, ResumeFrom = bundle, ResumeStage = "semantic" });
        Assert.Equal("[verse]\nsomething else", runner.Last!.Prompt);
    }

    [Fact]
    public async Task AStageTheBundleDoesNotHoldIsRefusedWithTheStagesItCanResumeAt()
    {
        (ModelSpec spec, _) = await Resident();
        ScorePlanResult plan = await _engine.Music.PlanScoreAsync(spec, Request() with { SaveStages = true });

        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => _engine.Music.GenerateAsync(spec,
            new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = plan.StageBundle, ResumeStage = "decode" }));

        Assert.Contains("'semantic'", error.Message);
        Assert.Contains("decode", error.Message);
    }

    [Fact]
    public async Task AScoreOnlyRunSavesTheScoreStageAndAResumeContinuesFromIt()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();

        ScorePlanResult plan = await _engine.Music.PlanScoreAsync(spec, Request() with { SaveStages = true });

        Assert.NotNull(plan.StageBundle);
        Assert.Equal(["score"], StageBundleInfo.Read(plan.StageBundle).Stages);
        await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = plan.StageBundle });
        Assert.Equal("semantic", runner.Last!.Resume!.Stage);
    }

    [Fact]
    public async Task ACheckpointOtherThanTheBundlesGivesOneWarningAndANote()
    {
        (ModelSpec spec, _) = await Resident();
        byte[] bundle = await SavedBundle(spec);
        using InferenceEngine other = new("cpu");
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        ModelSpec otherSpec = new() { Requested = "yue2", Modality = Modality.Music, LocalPath = path };
        FakeRunner runner = new(new CheckpointIdentity("other.safetensors", 11, new string('c', 64)));
        await other.AudioRuntime.Music.GetOrLoadAsync(MusicCatalog.Resolve("yue2").CacheKey(AudioModelSelector.Parse(otherSpec)), _ => Task.FromResult<IMusicRunner>(runner), CancellationToken.None);
        List<string> warnings = [];
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Warning) warnings.Add(message);
        });
        try
        {
            AudioResult result = await other.Music.GenerateAsync(otherSpec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle });

            Assert.Contains("fake.safetensors", result.Meta["resumeWarnings"]);
            Assert.Contains("other.safetensors", result.Meta["resumeWarnings"]);
            Assert.Single(warnings, line => line.Contains("other.safetensors", StringComparison.Ordinal));
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
    }

    public static TheoryData<string, Func<byte[], MusicRequest>, string> Refusals() => new()
    {
        { "a bundle that is no bundle", _ => new MusicRequest { Prompt = "", ResumeFrom = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }, "safetensors" },
        { "a stage name that is no stage", b => new MusicRequest { Prompt = "", ResumeFrom = b, ResumeStage = "mix" }, "'mix' is not a stage" },
        { "a stage with no bundle", _ => new MusicRequest { Prompt = "x", ResumeStage = "decode" }, "holds no bundle" },
        { "a cover", b => new MusicRequest { Prompt = "", ResumeFrom = b, Cover = new AudioClip { Data = [1] } }, "Cover" },
        { "a continuation", b => new MusicRequest { Prompt = "", ResumeFrom = b, Continuation = new AudioClip { Data = [1] } }, "Continuation" },
        { "an instrumental rewrite", b => new MusicRequest { Prompt = "", ResumeFrom = b, Instrumental = true }, "Instrumental" },
        { "a lyrics change at a stage that cannot take it", b => new MusicRequest { Prompt = "other", ResumeFrom = b, ResumeStage = "acoustic", Seed = 4 }, "Prompt" },
        { "a style change at a stage that cannot take it", b => new MusicRequest { Prompt = "", Genre = "metal", ResumeFrom = b, ResumeStage = "acoustic", Seed = 4 }, "Genre" },
        { "a new score at a stage that cannot take it", b => new MusicRequest { Prompt = "", Yue2Abc = "X:9\n", ResumeFrom = b, ResumeStage = "acoustic", Seed = 4 }, "Yue2Abc" },
        { "another planning mode at the acoustic stage", b => new MusicRequest { Prompt = "", Yue2Cot = "off", ResumeFrom = b, ResumeStage = "acoustic", Seed = 4 }, "Yue2Cot" },
        { "a decoder that is neither named nor a file", b => new MusicRequest { Prompt = "", ResumeFrom = b, Decoder = "no-such-decoder" }, "no-such-decoder" },
    };

    [Theory]
    [MemberData(nameof(Refusals))]
    public async Task ARequestTheFamilyCannotResumeIsRefusedByNameBeforeAnythingLoads(string what, Func<byte[], MusicRequest> request, string fragment)
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        Exception error = await Record.ExceptionAsync(() => _engine.Music.GenerateAsync(spec, request(bundle)));

        Assert.True(error is ArgumentException or NotSupportedException or HartsyInference.Core.Exceptions.HartsyInferenceException, $"{what}: {error?.GetType().Name}");
        Assert.Contains(fragment, error!.Message);
    }

    [Fact]
    public async Task AResumeCannotAlsoPlanAScore()
    {
        (ModelSpec spec, _) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => _engine.Music.PlanScoreAsync(spec, new MusicRequest { Prompt = "", ResumeFrom = bundle }));

        Assert.Contains("ResumeFrom", error.Message);
    }

    [Fact]
    public async Task AFamilyThatSavesNoStagesRefusesTheInputsByName()
    {
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(path, "not a model");
        ModelSpec musicgen = new() { Requested = "musicgen", Modality = Modality.Music, LocalPath = path };

        string saving = (await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.GenerateAsync(musicgen, Request() with { SaveStages = true }))).Message;
        string resuming = (await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.GenerateAsync(musicgen, Request() with { ResumeFrom = [1, 2, 3] }))).Message;
        string staged = (await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.GenerateAsync(musicgen, Request() with { ResumeStage = "decode" }))).Message;
        string decoder = (await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.GenerateAsync(musicgen, Request() with { Decoder = "legacy" }))).Message;

        Assert.Contains("SaveStages", saving);
        Assert.Contains("ResumeFrom", resuming);
        Assert.Contains("ResumeStage", staged);
        Assert.Contains("Decoder", decoder);
        Assert.Contains("yue2", saving, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ADecoderFileIsPassedToTheRunnerAndTheStandardNameIsTheCheckpointsOwn()
    {
        (ModelSpec spec, FakeRunner runner) = await Resident();
        string decoder = Path.Combine(_folder, "vae.safetensors");
        await File.WriteAllTextAsync(decoder, "x");

        await _engine.Music.GenerateAsync(spec, Request() with { Decoder = decoder });
        Assert.Equal(Path.GetFullPath(decoder), runner.Last!.DecoderFile);
        await _engine.Music.GenerateAsync(spec, Request() with { Decoder = "standard" });
        Assert.Null(runner.Last.DecoderFile);
        await _engine.Music.GenerateAsync(spec, Request() with { Decoder = "" });
        Assert.Null(runner.Last.DecoderFile);
    }

    [Fact]
    public async Task AResumeCountsOnlyTheStagesItRunsInItsProgress()
    {
        (ModelSpec spec, _) = await Resident();
        byte[] bundle = await SavedBundle(spec);
        StagedProgressTests.Collect sink = new();

        await _engine.Music.GenerateAsync(spec, new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle }, sink);

        Assert.Equal(["decode"], sink.Ticks.Select(t => t.Stage).Distinct());
        Assert.All(sink.Ticks, t => Assert.Equal(1, t.StageCount));
    }

    [Fact]
    public async Task ASavedBundleOfAResumeKeepsTheValuesTheStagesActuallyUsed()
    {
        (ModelSpec spec, _) = await Resident();
        byte[] bundle = await SavedBundle(spec);

        // The decode stage never reads Temperature, so the bundle it saves keeps the one that made the tokens.
        AudioResult again = await _engine.Music.GenerateAsync(spec,
            new MusicRequest { Prompt = "", Seed = 4, ResumeFrom = bundle, ResumeStage = "decode", Temperature = 0.1, SaveStages = true });

        StageBundleInfo info = StageBundleInfo.Read(again.StageBundle!);
        Assert.Equal("0.9", info.Request["Temperature"]);
    }
}
