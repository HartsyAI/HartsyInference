using HartsyInference.Audio.Io;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The music command's progress line, WAV format option, score file and footer, without a model.</summary>
public sealed class MusicCliTests
{
    private static string Run(bool redirected, params StepPreview[] ticks)
    {
        StringWriter writer = new();
        ConsoleStepProgress progress = new("generate", writer, redirected);
        foreach (StepPreview tick in ticks)
            progress.Report(tick);
        return writer.ToString();
    }

    [Fact]
    public void ATickWithoutAStageKeepsTheOriginalLine()
    {
        string output = Run(redirected: true, new StepPreview { Step = 3, TotalSteps = 20 });

        Assert.Equal("\r  generate [3/20]", output);
    }

    [Fact]
    public void AStagedTickNamesTheStageItsPositionTheStepAndThePercent()
    {
        string output = Run(redirected: false, new StepPreview
        {
            Stage = "semantic", StageIndex = 2, StageCount = 4, Step = 30, TotalSteps = 120, OverallFraction = 0.375f,
        });

        Assert.Contains("generate semantic 2/4 [30/120] 38%", output);
        Assert.StartsWith("\r", output);
    }

    [Fact]
    public void RedirectedOutputGetsOneLinePerStageAndOneAtTheEnd()
    {
        List<StepPreview> ticks = [];
        for (int i = 1; i <= 500; i++)
            ticks.Add(new StepPreview { Stage = "semantic", StageIndex = 1, StageCount = 2, Step = i, TotalSteps = 500, OverallFraction = i / 1000f });
        ticks.Add(new StepPreview { Stage = "decode", StageIndex = 2, StageCount = 2, Step = 1, TotalSteps = 1, OverallFraction = 1f });

        string[] lines = Run(redirected: true, [.. ticks]).Split('\n', StringSplitOptions.RemoveEmptyEntries);

        Assert.Equal(2, lines.Length);
        Assert.Contains("semantic 1/2", lines[0]);
        Assert.Contains("decode 2/2", lines[1]);
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("pcm16", WavSampleFormat.Pcm16)]
    [InlineData("PCM24", WavSampleFormat.Pcm24)]
    [InlineData("float32", WavSampleFormat.Float32)]
    public void AKnownWavFormatIsParsed(string? text, WavSampleFormat? expected)
    {
        Assert.True(MusicArtifact.TryParseWavFormat(text, out WavSampleFormat? format, out string? error));
        Assert.Equal(expected, format);
        Assert.Null(error);
    }

    [Fact]
    public void AnUnknownWavFormatIsAnErrorThatNamesTheChoices()
    {
        Assert.False(MusicArtifact.TryParseWavFormat("mp3", out _, out string? error));

        Assert.Contains("pcm16, pcm24, float32", error);
        Assert.Contains("mp3", error);
    }

    private static AudioResult Result(Dictionary<string, string> meta) =>
        new() { Data = [1, 2], Format = "wav", DurationSeconds = 10, SampleRate = 24000, Meta = meta };

    [Fact]
    public void AScoreInTheMetaBecomesAnAbcCompanionNextToTheWav()
    {
        GeneratedArtifact artifact = MusicArtifact.Build(Result(new() { ["abc"] = "X:1\nK:C\nCDEF|" }), TimeSpan.FromSeconds(20));
        string folder = Directory.CreateTempSubdirectory("music-cli").FullName;
        try
        {
            string saved = ArtifactWriter.Write(artifact, folder, "a song", force: false)!;

            string abc = Path.ChangeExtension(saved, "abc");
            Assert.True(File.Exists(abc), $"{abc} was not written");
            Assert.Equal("X:1\nK:C\nCDEF|", File.ReadAllText(abc));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void WithoutAScoreThereIsNoCompanion() =>
        Assert.Empty(MusicArtifact.Build(Result([]), TimeSpan.FromSeconds(5)).Companions);

    [Fact]
    public void TheFooterGivesLengthRateFormatTimeSpeedAndOnlyTheFlagsThatAreTrue()
    {
        GeneratedArtifact plain = MusicArtifact.Build(Result(new() { ["channels"] = "2" }), TimeSpan.FromSeconds(25));
        GeneratedArtifact flagged = MusicArtifact.Build(
            Result(new() { ["truncated"] = "true", ["ignoredInputs"] = "bpm" }), TimeSpan.FromSeconds(25));

        Assert.Equal("10.0s", plain.Meta["length"]);
        Assert.Equal("24000 Hz", plain.Meta["sample rate"]);
        Assert.Equal("2", plain.Meta["channels"]);
        Assert.Equal("wav pcm16", plain.Meta["format"]);
        Assert.Equal("25.0s", plain.Meta["took"]);
        Assert.Equal("2.50x", plain.Meta["real-time factor"]);
        Assert.DoesNotContain("truncated", plain.Meta.Keys);
        Assert.DoesNotContain("ignored inputs", plain.Meta.Keys);
        Assert.Contains("truncated", flagged.Meta.Keys);
        Assert.Equal("bpm", flagged.Meta["ignored inputs"]);
    }

    [Fact]
    public void TheCreditAModelsLicenceAsksForShowsInTheFooter()
    {
        Assert.Equal("ACE Music", MusicArtifact.Build(Result(new() { ["attribution"] = "ACE Music" }), TimeSpan.Zero).Meta["music by"]);
        Assert.DoesNotContain("music by", MusicArtifact.Build(Result([]), TimeSpan.Zero).Meta.Keys);
    }

    [Fact]
    public void ANonDefaultWavFormatShowsInTheFooter() =>
        Assert.Equal("wav float32", MusicArtifact.Build(Result(new() { ["wavFormat"] = "float32" }), TimeSpan.Zero).Meta["format"]);
}
