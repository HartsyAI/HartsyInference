using HartsyInference.Audio.Models.Music;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Services;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>How a music request reaches ACE Music V1 Flash: the recipe's values, the field mapping and what is refused.</summary>
public sealed class AceFlashMusicModelTests
{
    private static MusicRequest Request() => new() { Genre = "Warm folk, acoustic guitar", Prompt = "[Verse]\nMorning light" };

    [Fact]
    public void Defaults_LeaveTheLengthToTheModel()
    {
        MusicRequest resolved = MusicRecipeRegistry.Resolve("acemusicflash")!.Defaults.Apply(Request());
        Assert.Null(resolved.Duration);
        Assert.Equal(16, resolved.InferSteps);
        Assert.Equal(1, resolved.Shift);
        AceFlashSongRequest song = AceFlashMusicModel.BuildRequest(resolved);
        Assert.Null(song.Duration);
        Assert.Equal(AceFlashSampling.Plan, song.PlanSampling);
        Assert.Equal(AceFlashSampling.Music, song.MusicSampling);
        Assert.Equal(AceFlashSampling.Score, song.ScoreSampling);
        Assert.False(song.WriteScore);
        Assert.False(resolved.WholeSong);
    }

    [Fact]
    public void TheScore_CanBeLeftOutAndHasItsOwnSampling()
    {
        Assert.False(AceFlashMusicModel.BuildRequest(Request() with { Yue2Cot = "off" }).WriteScore);
        AceFlashSongRequest song = AceFlashMusicModel.BuildRequest(Request() with
        {
            Yue2Cot = "full", Yue2AbcTemperature = 0.5, Yue2AbcTopK = 10, Yue2AbcTopP = 0.8, Yue2AbcRepetitionPenalty = 1.1, Yue2AbcPenaltyWindow = 20,
        });
        Assert.True(song.WriteScore);
        Assert.Equal(new AceFlashSampling { Temperature = 0.5f, TopK = 10, TopP = 0.8f, RepetitionPenalty = 1.1f, PenaltyWindow = 20 }, song.ScoreSampling);
        Assert.Throws<NotSupportedException>(() => AceFlashMusicModel.BuildRequest(Request() with { Yue2Cot = "melody" }));
    }

    /// <summary>Every stage the pipeline names is in the run's table. The plan opens the first stage and moves nothing.</summary>
    [Theory]
    [InlineData(null, null, new[] { "tokens", "flow", "decode" })]
    [InlineData("off", "off", new[] { "tokens", "flow", "decode" })]
    [InlineData("Full", null, new[] { "score", "tokens", "flow", "decode" })]
    [InlineData(null, "Light", new[] { "tokens", "flow", "decode", "cleanup" })]
    public void Progress_NamesTheStagesOfTheRun(string? cot, string? cleanup, string[] expected)
    {
        MusicRequest request = Request() with { Yue2Cot = cot, Cleanup = cleanup };
        IReadOnlyList<(string Name, double Weight)> stages = AceFlashMusicModel.Stages(request);
        Assert.Equal(expected, stages.Select(stage => stage.Name));
        StagedProgressTests.Collect sink = new();
        StagedProgress progress = new(stages, sink);
        Action<string, int, int> report = AceFlashMusicModel.Reporter(progress, request);
        report("plan", 0, 512);
        report("plan", 90, 512);
        Assert.All(sink.Ticks, tick => Assert.Equal((expected[0], 0f), (tick.Stage, tick.OverallFraction)));
        foreach (string stage in expected)
        {
            for (int done = 1; done <= 4; done++) report(stage, done, 5);
        }
        progress.Complete();
        StagedProgressTests.AssertWellFormed(stages, sink.Ticks);
        Assert.Equal(expected, sink.Ticks.Select(tick => tick.Stage).Distinct());
    }

    [Fact]
    public void TheScore_TravelsUnderTheSharedKeys()
    {
        AceFlashSong song = new(AceFlashPlan.Parse("<think>\nduration: 60\n</think>"), 60, "X:1\nK:C\nCDEF|\n", true, [1]);
        Dictionary<string, string> meta = AceFlashMusicModel.Describe(song);
        Assert.Equal((song.Score, "true"), (meta["abc"], meta["abcTruncated"]));
        meta = AceFlashMusicModel.Describe(song with { Score = null, ScoreTruncated = false });
        Assert.False(meta.ContainsKey("abc"));
        Assert.Equal("false", meta["abcTruncated"]);
    }

    [Fact]
    public void Fields_ReachTheStageTheyBelongTo()
    {
        AceFlashSongRequest song = AceFlashMusicModel.BuildRequest(Request() with
        {
            Seed = 7, Duration = 45, Bpm = 96, KeyScale = "D major", TimeSignature = "3", VocalLanguage = "en",
        });
        Assert.Equal("Warm folk, acoustic guitar", song.Caption);
        Assert.Equal("[Verse]\nMorning light", song.Lyrics);
        Assert.Equal((7, 45.0, 96), ((int)song.Seed, song.Duration!.Value, song.Bpm!.Value));
        Assert.Equal(("D major", "3", "en"), (song.KeyScale, song.TimeSignature, song.Language));
        Assert.Equal((AceFlashSolver.DefaultSteps, 1f, false), (song.Steps, song.Shift, song.WholeSong));
        song = AceFlashMusicModel.BuildRequest(Request() with { InferSteps = 8, Shift = 2.5, WholeSong = true });
        Assert.Equal((8, 2.5f, true), (song.Steps, song.Shift, song.WholeSong));
    }

    [Fact]
    public void Sampling_ReachesTheStageItBelongsTo()
    {
        AceFlashSongRequest song = AceFlashMusicModel.BuildRequest(Request() with
        {
            Temperature = 0.8, TopK = 50, TopP = 0.9, RepetitionPenalty = 1.1, LmTemperature = 0.7, LmTopK = 20, LmTopP = 0.85,
        });
        Assert.Equal(AceFlashSampling.Music with { Temperature = 0.8f, TopK = 50, TopP = 0.9f, RepetitionPenalty = 1.1f }, song.MusicSampling);
        Assert.Equal(AceFlashSampling.Plan with { Temperature = 0.7f, TopK = 20, TopP = 0.85f }, song.PlanSampling);
    }

    [Fact]
    public void UnsupportedRequests_AreRefusedByName()
    {
        Assert.Throws<ArgumentException>(() => AceFlashMusicModel.BuildRequest(Request() with { Genre = " " }));
        Assert.Contains("guidance", Assert.Throws<NotSupportedException>(() => AceFlashMusicModel.BuildRequest(Request() with { CfgScale = 4 })).Message, StringComparison.Ordinal);
        Assert.Contains("ABC", Assert.Throws<NotSupportedException>(() => AceFlashMusicModel.BuildRequest(Request() with { Yue2Abc = "X:1" })).Message, StringComparison.Ordinal);
        Assert.Contains("midpoint", Assert.Throws<NotSupportedException>(() => AceFlashMusicModel.BuildRequest(Request() with { InferMethod = "ode" })).Message, StringComparison.Ordinal);
    }
    [Fact]
    public void AnUnknownCleanupWord_IsRefusedBeforeAModelLoads()
    {
        foreach (string? word in (string?[])[null, "", "off", "Buzz", "light", "strong"])
            MusicService.RejectInvalidTunables(Request() with { Cleanup = word });
        ArgumentException error = Assert.Throws<ArgumentException>(() => MusicService.RejectInvalidTunables(Request() with { Cleanup = "medium" }));
        Assert.Contains("off, buzz, light or strong", error.Message, StringComparison.Ordinal);
    }
}
