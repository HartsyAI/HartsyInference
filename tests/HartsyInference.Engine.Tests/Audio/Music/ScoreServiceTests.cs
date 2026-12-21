using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The score service: what it refuses, with which exception, and the warnings a generation carries for a score it still uses as written.</summary>
public sealed class ScoreServiceTests
{
    private static string Score(string vocal, string ins = "Z|")
        => "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=88\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
            + "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n% verse\nV: Vocal\n" + vocal + "\nV: Ins\n" + ins + "\n";

    private readonly ScoreService _service = new();

    [Fact]
    public void Validate_ReportsAnInvalidScoreWithoutThrowing()
    {
        ScoreValidationReport report = _service.Validate(Score("C16|"));
        Assert.False(report.Valid);
        Assert.Equal(11, report.Errors[0].Line);
        Assert.Null(report.Facts);
        Assert.True(_service.Validate(Score("C32|")).Valid);
    }

    [Fact]
    public void Transform_OfAnInvalidScore_ThrowsTheParsersExceptionWithItsLine()
    {
        AbcScoreException error = Assert.Throws<AbcScoreException>(() => _service.StripChords(Score("C16|")));
        Assert.Equal(11, error.Line);
        Assert.Throws<AbcScoreException>(() => _service.Instrumental(Score("C16|")));
        Assert.Throws<AbcScoreException>(() => _service.Compare(Score("C16|"), Score("C32|")));
    }

    [Fact]
    public void AnOtherRefusal_IsAnArgumentException()
        => Assert.Throws<ArgumentException>(() => _service.Instrumental(Score("C32|", "E32|"), OverlapPolicy.Error));

    [Fact]
    public void Describe_ReturnsAtMostTwentyLinesAndThenOneSummary()
    {
        string text = Score("C16|C16|C16|C16|", "Z4|") + string.Concat(Enumerable.Repeat("V: Vocal\nC16|C16|C16|C16|\nV: Ins\nZ4|\n", 8));
        ScoreValidation all = AbcScoreParser.Validate(text);
        int total = all.Errors.Count + all.Warnings.Count;
        Assert.True(total > 25);
        IReadOnlyList<string> lines = ScoreService.Describe(text);
        Assert.Equal(ScoreService.MaxDescribedLines + 1, lines.Count);
        Assert.Equal($"and {total - ScoreService.MaxDescribedLines} more", lines[^1]);
        Assert.Equal(2, ScoreService.Describe(Score("C16|C16|", "Z2|")).Count(l => l.StartsWith("Score error", StringComparison.Ordinal)));
    }

    [Fact]
    public void TheSizeLimitIs200000Characters() => Assert.Equal(200_000, ScoreService.MaxTextChars);

    [Fact]
    public void AScoreOverTheSizeLimit_IsRefusedBeforeItIsRead()
    {
        string huge = new('x', ScoreService.MaxTextChars + 1);
        Assert.Throws<ArgumentException>(() => _service.Validate(huge));
        Assert.Throws<ArgumentException>(() => _service.StripChords(huge));
    }

    [Fact]
    public void TheEngineExposesTheService()
    {
        using InferenceEngine engine = new("cpu");
        Assert.NotNull(engine.Score);
    }

    [Fact]
    public void AScoreWithProblems_ProducesWarnings_ForAFamilyThatTakesAScore_AndNoneWhenPlanningIsOff()
    {
        MusicConstraints constraints = MusicRecipeRegistry.Resolve("yue2")!.Constraints;
        IReadOnlyList<string> problems = MusicService.ScoreProblems(constraints, new MusicRequest { Prompt = "x", Yue2Abc = Score("C16|") });
        Assert.Contains("line 11", problems[0], StringComparison.Ordinal);
        Assert.Empty(MusicService.ScoreProblems(constraints, new MusicRequest { Prompt = "x", Yue2Abc = Score("C16|"), Yue2Cot = "off" }));
        Assert.Empty(MusicService.ScoreProblems(constraints, new MusicRequest { Prompt = "x", Yue2Abc = Score("C32|") }));
        Assert.Empty(MusicService.ScoreProblems(constraints, new MusicRequest { Prompt = "x" }));
    }

    [Fact]
    public void AFamilyThatTakesNoScore_IsNeverChecked()
    {
        MusicConstraints constraints = MusicRecipeRegistry.Resolve("musicgen")!.Constraints;
        Assert.Empty(MusicService.ScoreProblems(constraints, new MusicRequest { Prompt = "x", Yue2Abc = Score("C16|") }));
    }

    [Fact]
    public void TheWarningsReachTheResultNotes()
    {
        MusicAudio audio = new() { Left = [0f] };
        Dictionary<string, string> meta = MusicService.BuildMeta("k", 1, audio, [], scoreWarnings: ["a", "b"]);
        Assert.Equal("a\nb", meta[MusicService.ScoreWarningsKey]);
        Assert.DoesNotContain(MusicService.ScoreWarningsKey, MusicService.BuildMeta("k", 1, audio, []).Keys);
    }
}
