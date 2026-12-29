using System.Text.Json.Nodes;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Checkpoints;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The stage and decoder flags of <c>hartsy music</c> and its batch file: they reach the request, and a batch is checked line by line before anything runs, runs one song at a time, and
/// keeps going when one fails.</summary>
[Collection("DownloadPermission")]
public sealed class MusicStagesCliTests : IDisposable
{
    private static readonly ModelSpec Spec = new() { Requested = "yue2", Modality = Modality.Music };

    private readonly string _folder = Directory.CreateTempSubdirectory("stages-cli").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static (int Code, string Output) RunMusic(params string[] args)
    {
        using StringWriter writer = new();
        IAnsiConsole console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(writer), Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 400;
        IAnsiConsole previous = AnsiConsole.Console;
        AnsiConsole.Console = console;
        try
        {
            CommandApp app = new();
            app.Configure(config =>
            {
                config.ConfigureConsole(console);
                config.AddCommand<MusicCommand>("music");
            });
            using IDisposable? noDownloads = ModelAcquisition.RefuseAtStart(canAsk: false);
            return (app.Run(["music", .. args, "-b", "cpu", "-q"]), writer.ToString());
        }
        finally
        {
            AnsiConsole.Console = previous;
        }
    }

    /// <summary>A real bundle with <paramref name="seed"/>, written from the codec the engine itself uses.</summary>
    private string Bundle(int seed = 42)
    {
        StageOutputs outputs = Yue2StageSchema.ToOutputs(new Yue2Stages { ScoreText = "X:1\n", ScoreIds = [1, 2], Codec = [3, 4], Latents = new float[2 * 64] }, 64);
        StageBundle bundle = new(StageBundleCodec.CurrentVersion, "yue2", new CheckpointIdentity("c.safetensors", 1, new string('a', 64)), "2.0.0",
            new Dictionary<string, string> { ["Prompt"] = "words", ["Seed"] = seed.ToString() }, outputs);
        string path = Path.Combine(_folder, $"bundle-{seed}.safetensors");
        File.WriteAllBytes(path, StageBundleCodec.Write(Yue2StageSchema.Schema, bundle));
        return path;
    }

    [Fact]
    public void TheStageAndDecoderFlagsReachTheRequest()
    {
        string bundle = Bundle();
        ParamState parameters = new(Modality.Music);
        parameters.Put("save-stages", "true");
        parameters.Put("from-stages", bundle);
        parameters.Put("stage", "acoustic");
        parameters.Put("vae", "legacy");

        MusicRequest request = GenerationDispatch.BuildMusicRequest("", parameters);

        Assert.True(request.SaveStages);
        Assert.Equal(File.ReadAllBytes(bundle), request.ResumeFrom);
        Assert.Equal("acoustic", request.ResumeStage);
        Assert.Equal("legacy", request.Decoder);
    }

    [Fact]
    public void TheCommandsOwnMappingSendsTheResumeAndDecoderFlags()
    {
        string bundle = Bundle();
        MusicCommand.Settings settings = new() { FromStages = bundle, Stage = "acoustic", Vae = "legacy" };

        MusicRequest request = GenerationDispatch.BuildMusicRequest("", MusicCommand.BuildParameters(settings));

        Assert.Equal(File.ReadAllBytes(bundle), request.ResumeFrom);
        Assert.Equal("acoustic", request.ResumeStage);
        Assert.Equal("legacy", request.Decoder);
    }

    [Fact]
    public void WithTheFlagsUnsetTheRequestIsAsBefore()
    {
        MusicRequest request = GenerationDispatch.BuildMusicRequest("la", new ParamState(Modality.Music));

        Assert.False(request.SaveStages);
        Assert.Null(request.ResumeFrom);
        Assert.Null(request.ResumeStage);
        Assert.Null(request.Decoder);
        Assert.Null(request.Seed);
    }

    [Fact]
    public void AResumeThatNamesNoSeedLeavesItToTheBundleAndOneThatNamesOneUsesIt()
    {
        string bundle = Bundle(seed: 42);
        ParamState keeps = new(Modality.Music);
        keeps.Put("from-stages", bundle);
        ParamState gives = new(Modality.Music);
        gives.Put("from-stages", bundle);
        gives.Put("seed", "7");

        Assert.Null(GenerationDispatch.BuildMusicRequest("", keeps).Seed);
        Assert.Equal(7, GenerationDispatch.BuildMusicRequest("", gives).Seed);
    }

    [Fact]
    public void ABundleThatIsNotThereStopsTheRunBeforeAnyModelIsOffered()
    {
        (int code, string output) = RunMusic("--from-stages", Path.Combine(_folder, "missing.safetensors"), "-m", "yue2");

        Assert.NotEqual(0, code);
        Assert.Contains("Stage bundle not found", output);
    }

    [Fact]
    public void ADamagedBundleStopsTheRunBeforeAnyModelIsOffered()
    {
        string bad = Path.Combine(_folder, "bad.safetensors");
        File.WriteAllBytes(bad, [1, 2, 3, 4, 5, 6, 7, 8, 9]);

        (int code, string output) = RunMusic("--from-stages", bad, "-m", "yue2");

        Assert.NotEqual(0, code);
        Assert.Contains("stage bundle", output, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TheNewOptionsAreNamedInTheHelp()
    {
        (int _, string help) = RunMusic("--help");

        foreach (string option in new[] { "--save-stages", "--from-stages", "--stage", "--vae", "--batch", "--skip-done" })
        {
            Assert.Contains(option, help);
        }
    }

    private static MusicRequest Defaults() => new() { Prompt = "", Genre = "pop", Seed = 3, Duration = 30 };

    private static IReadOnlyList<MusicBatchSong> Parse(string[] lines, out IReadOnlyList<string> errors) => MusicBatchFile.Parse(lines, Defaults(), out errors);

    [Fact]
    public void ALineTakesTheCommandLinesValuesAndReplacesTheOnesItNames()
    {
        IReadOnlyList<MusicBatchSong> songs = Parse([
            """{"id":"one","prompt":"[verse] la"}""",
            "",
            "# a comment",
            """{"id":"two","prompt":"[verse] na","genre":"jazz","seed":9,"output":"takes/two.wav"}""",
            """{"prompt":"third"}""",
        ], out IReadOnlyList<string> errors);

        Assert.Empty(errors);
        Assert.Equal(["one", "two", "song-005"], songs.Select(s => s.Id));
        Assert.Equal("pop", songs[0].Request.Genre);
        Assert.Equal(3, songs[0].Request.Seed);
        Assert.Equal(30, songs[0].Request.Duration);
        Assert.Equal("jazz", songs[1].Request.Genre);
        Assert.Equal(9, songs[1].Request.Seed);
        Assert.Equal("takes/two", songs[1].Stem);
        Assert.Equal("one", songs[0].Stem);
        Assert.Equal([1, 4, 5], songs.Select(s => s.Line));
    }

    [Fact]
    public void ABatchLineThatResumesAndNamesNoSeedLeavesTheSeedToTheBundle()
    {
        MusicRequest defaults = new() { Prompt = "", Genre = "pop", Duration = 30 };
        IReadOnlyList<MusicBatchSong> songs = MusicBatchFile.Parse([
            """{"id":"resumed","resumeFrom":"AAEC","resumeStage":"acoustic"}""",
            """{"id":"named","resumeFrom":"AAEC","resumeStage":"acoustic","seed":5}""",
            """{"id":"fresh"}""",
        ], defaults, out IReadOnlyList<string> errors);

        Assert.Empty(errors);
        Assert.Null(songs[0].Request.Seed);
        Assert.Equal(5, songs[1].Request.Seed);
        Assert.Null(songs[2].Request.Seed);
    }

    [Theory]
    [InlineData("""{"output":"C:\\take.wav"}""")]
    [InlineData("""{"output":"z:take.wav"}""")]
    [InlineData("""{"id":"D:take"}""")]
    public void DriveQualifiedNamesAreRefusedOnEveryHost(string line)
    {
        Assert.Empty(Parse([line], out IReadOnlyList<string> errors));
        Assert.Contains("relative path", Assert.Single(errors));
    }

    [Fact]
    public void EveryBadLineIsReportedWithItsNumberAndTheGoodOnesAreStillRead()
    {
        IReadOnlyList<MusicBatchSong> songs = Parse([
            """{"id":"good","prompt":"la"}""",
            """{"id":"typo","prompt":"la","tempo":120}""",
            "this is not json",
            """{"id":"good","prompt":"again"}""",
            """{"id":"m","prompt":"la","model":"acestep"}""",
            """{"id":"up","prompt":"la","output":"../../escape.wav"}""",
            """{"id":"abs","prompt":"la","output":"C:/Windows/x.wav"}""",
            """["not","an","object"]""",
            """{"id":"blank","prompt":"la","seed":"seven"}""",
        ], out IReadOnlyList<string> errors);

        Assert.Equal(["good"], songs.Select(s => s.Id));
        Assert.Equal(8, errors.Count);
        Assert.StartsWith("line 2:", errors[0]);
        Assert.Contains("tempo", errors[0]);
        Assert.StartsWith("line 3:", errors[1]);
        Assert.StartsWith("line 4:", errors[2]);
        Assert.Contains("line 1", errors[2]);
        Assert.StartsWith("line 5:", errors[3]);
        Assert.Contains("one model", errors[3]);
        Assert.StartsWith("line 6:", errors[4]);
        Assert.StartsWith("line 7:", errors[5]);
        Assert.StartsWith("line 8:", errors[6]);
        Assert.StartsWith("line 9:", errors[7]);
    }

    [Fact]
    public void AFileWithNoSongIsRefused()
    {
        Parse(["", "# nothing"], out IReadOnlyList<string> errors);

        Assert.Contains("no song", Assert.Single(errors));
    }

    /// <summary>A music service that records what it ran, refuses what it is told to, and writes a tiny WAV.</summary>
    private sealed class FakeMusic : IMusicService
    {
        public List<string> Ran { get; } = [];

        public Func<MusicRequest, bool>? Fails { get; init; }

        public Action<string>? After { get; init; }

        public void Validate(ModelSpec spec, MusicRequest request, bool scoreOnly = false)
        {
            if (request.Prompt == "refused") throw new ArgumentException("this prompt is refused");
        }

        public Task<AudioResult> GenerateAsync(ModelSpec spec, MusicRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
        {
            cancel.ThrowIfCancellationRequested();
            Ran.Add(request.Prompt);
            After?.Invoke(request.Prompt);
            if (Fails?.Invoke(request) == true) throw new InvalidOperationException($"{request.Prompt} blew up");
            return Task.FromResult(new AudioResult
            {
                Data = [1, 2, 3], Format = "wav", DurationSeconds = 1.5, SampleRate = 8000,
                Meta = new Dictionary<string, string> { ["abc"] = "X:1\n", ["seed"] = (request.Seed ?? 0).ToString() },
                StageBundle = request.SaveStages ? [9, 9] : null,
            });
        }

        public Task<ScorePlanResult> PlanScoreAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default, IProgress<StepPreview>? progress = null)
            => throw new NotSupportedException();

        public Task<ScorePlanResult> BudgetAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default) => throw new NotSupportedException();
    }

    private static IReadOnlyList<MusicBatchSong> Songs(params string[] prompts)
        => [.. prompts.Select((p, i) => new MusicBatchSong(i + 1, $"s{i + 1}", $"s{i + 1}", new MusicRequest { Prompt = p, SaveStages = true }))];

    private static List<JsonObject> Results(string folder)
        => [.. File.ReadAllLines(Path.Combine(folder, MusicBatch.ResultsFile)).Select(l => (JsonObject)JsonNode.Parse(l)!)];

    [Fact]
    public void ASongThatFailsDoesNotStopTheRestAndTheExitCodeSaysSo()
    {
        FakeMusic music = new() { Fails = r => r.Prompt == "bad" };

        int code = MusicBatch.RunSongs(music, Spec, Songs("good", "bad", "also good"), _folder, skipDone: false, quiet: true, CancellationToken.None);

        Assert.Equal(MusicBatch.FailedExitCode, code);
        Assert.Equal(["good", "bad", "also good"], music.Ran);
        List<JsonObject> results = Results(_folder);
        Assert.Equal([true, false, true], results.Select(r => r["ok"]!.GetValue<bool>()));
        Assert.Contains("blew up", results[1]["error"]!.GetValue<string>());
        Assert.True(File.Exists(Path.Combine(_folder, "s1.wav")));
        Assert.False(File.Exists(Path.Combine(_folder, "s2.wav")));
        Assert.True(File.Exists(Path.Combine(_folder, "s3.wav")));
        Assert.Equal("X:1\n", File.ReadAllText(Path.Combine(_folder, "s1.abc")));
        Assert.Equal([9, 9], File.ReadAllBytes(Path.Combine(_folder, "s1.stages.safetensors")));
        Assert.Equal("s1.wav", results[0]["wav"]!.GetValue<string>());
        Assert.Equal("s1.stages.safetensors", results[0]["stages"]!.GetValue<string>());
    }

    [Fact]
    public void AllSongsMadeGivesExitCodeZeroAndOneResultLinePerSong()
    {
        int code = MusicBatch.RunSongs(new FakeMusic(), Spec, Songs("a", "b"), _folder, skipDone: false, quiet: true, CancellationToken.None);

        Assert.Equal(0, code);
        Assert.Equal(2, Results(_folder).Count);
    }

    [Fact]
    public void ARerunSkipsOnlyTheSongsThatFinishedAndOnlyWhenAsked()
    {
        FakeMusic first = new() { Fails = r => r.Prompt == "bad" };
        MusicBatch.RunSongs(first, Spec, Songs("good", "bad"), _folder, skipDone: false, quiet: true, CancellationToken.None);

        FakeMusic plain = new();
        MusicBatch.RunSongs(plain, Spec, Songs("good", "bad"), _folder, skipDone: false, quiet: true, CancellationToken.None);
        FakeMusic again = new();
        File.Delete(Path.Combine(_folder, "s2.wav"));
        int code = MusicBatch.RunSongs(again, Spec, Songs("good", "bad"), _folder, skipDone: true, quiet: true, CancellationToken.None);

        Assert.Equal(["good", "bad"], plain.Ran);
        Assert.Equal(["bad"], again.Ran);
        Assert.Equal(0, code);
        Assert.Equal([true, true], Results(_folder).Select(r => r["ok"]!.GetValue<bool>()));
    }

    [Fact]
    public void ASongWhoseWavIsGoneIsRunAgainEvenWhenAskedToSkipDoneOnes()
    {
        MusicBatch.RunSongs(new FakeMusic(), Spec, Songs("a", "b"), _folder, skipDone: false, quiet: true, CancellationToken.None);
        File.Delete(Path.Combine(_folder, "s1.wav"));
        FakeMusic again = new();

        MusicBatch.RunSongs(again, Spec, Songs("a", "b"), _folder, skipDone: true, quiet: true, CancellationToken.None);

        Assert.Equal(["a"], again.Ran);
    }

    [Fact]
    public void StoppingEndsTheSongInProgressAndLeavesTheRestUnrunWithTheirLinesWritten()
    {
        using CancellationTokenSource stop = new();
        FakeMusic music = new() { After = prompt => { if (prompt == "second") stop.Cancel(); } };

        int code = MusicBatch.RunSongs(music, Spec, Songs("first", "second", "third", "fourth"), _folder, skipDone: false, quiet: true, stop.Token);

        Assert.Equal(130, code);
        Assert.Equal(["first", "second"], music.Ran);
        List<JsonObject> results = Results(_folder);
        Assert.Equal(4, results.Count);
        Assert.Equal([true, true, false, false], results.Select(r => r["ok"]!.GetValue<bool>()));
        Assert.Contains("not run", results[3]["error"]!.GetValue<string>());
    }

    [Fact]
    public void ARefusedSongIsNamedWithItsLineAndNothingRuns()
    {
        FakeMusic music = new();
        IReadOnlyList<MusicBatchSong> songs = [.. Songs("fine"), new MusicBatchSong(7, "odd", "odd", new MusicRequest { Prompt = "refused" })];

        IReadOnlyList<string> problems = MusicBatch.Problems(music, Spec, songs);

        Assert.Equal("line 7 (odd): this prompt is refused", Assert.Single(problems));
        Assert.Empty(music.Ran);
    }

    [Fact]
    public void ASongInASubfolderGetsItsFolder()
    {
        IReadOnlyList<MusicBatchSong> songs = [new MusicBatchSong(1, "a", "takes/a", new MusicRequest { Prompt = "x" })];

        MusicBatch.RunSongs(new FakeMusic(), Spec, songs, _folder, skipDone: false, quiet: true, CancellationToken.None);

        Assert.True(File.Exists(Path.Combine(_folder, "takes", "a.wav")));
        Assert.Equal("takes/a.wav", Results(_folder)[0]["wav"]!.GetValue<string>());
    }
}
