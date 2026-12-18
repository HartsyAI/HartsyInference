using System.Text;
using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Requests;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The cover and instrumental flags of <c>hartsy music</c>, and the score files of <c>hartsy transcribe</c>: they reach the request, and a request that cannot run
/// is refused before any model is offered for download.</summary>
[Collection("DownloadPermission")]
public sealed class MusicCoverInstrumentalCliTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("cover-cli").FullName;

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

    private string Recording()
    {
        string path = Path.Combine(_folder, "song.wav");
        File.WriteAllBytes(path, [1, 2, 3, 4]);
        return path;
    }

    [Fact]
    public void TheFlagsReachTheRequest()
    {
        ParamState parameters = new(Modality.Music);
        Assert.True(parameters.TrySet("cover", Recording()));
        Assert.True(parameters.TrySet("keep-harmony", "true"));
        Assert.True(parameters.TrySet("instrumental", "true"));

        MusicRequest request = GenerationDispatch.BuildMusicRequest("", parameters);

        Assert.Equal([1, 2, 3, 4], request.Cover!.Data);
        Assert.Equal("wav", request.Cover.Format);
        Assert.True(request.KeepHarmony);
        Assert.True(request.Instrumental);
    }

    [Fact]
    public void WithTheFlagsUnsetTheRequestIsAsBefore()
    {
        MusicRequest request = GenerationDispatch.BuildMusicRequest("la", new ParamState(Modality.Music));

        Assert.Null(request.Cover);
        Assert.False(request.KeepHarmony);
        Assert.False(request.Instrumental);
    }

    [Fact]
    public void AMissingRecordingStopsTheRunBeforeAnythingIsFetched()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        (int code, string output) = RunMusic("la la", "-m", "yue2", "--cover", Path.Combine(_folder, "nope.wav"));

        Assert.NotEqual(0, code);
        Assert.Contains("nope.wav", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void ACoverOnTheCpuIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        (int code, string output) = RunMusic("la la", "-m", "yue2", "--cover", Recording());

        Assert.NotEqual(0, code);
        Assert.Contains("SheetSage2 needs a GPU", output);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void ACoverWithAGivenScoreIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        (int code, string output) = RunMusic("la la", "-m", "yue2", "--cover", Recording(), "--abc", "X:1");

        Assert.NotEqual(0, code);
        Assert.Contains("--abc", output);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void AnInstrumentalOnAFamilyThatCannotIsRefusedByNameBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        (int code, string output) = RunMusic("-m", "musicgen", "--instrumental");

        Assert.NotEqual(0, code);
        Assert.Contains("Instrumental", output);
        Assert.Contains("musicgen", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void AnInstrumentalNeedsNoPromptAndItsBadScoreIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        (int code, string output) = RunMusic("-m", "yue2", "--instrumental", "--abc", "not a score");

        Assert.NotEqual(0, code);
        Assert.DoesNotContain("A prompt is required", output);
        Assert.Contains("score", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    private static ScoreTranscriptResult Score(bool truncated = false) => new()
    {
        FullAbc = "X:1\n\"C\"C|\n", MelodyAbc = "X:1\nC|\n", Duration = 12.5, WindowCount = 3, Truncated = truncated,
    };

    [Fact]
    public void ATranscribedScoreIsWrittenAsTwoFilesAndNeverOverwritesAnEarlierPair()
    {
        GeneratedArtifact artifact = GenerationDispatch.ScoreArtifact(Score(), "C:/music/take one.wav", json: false);

        string? first = ArtifactWriter.Write(artifact, _folder, "ignored", force: true);
        string? second = ArtifactWriter.Write(artifact, _folder, "ignored", force: true);

        Assert.Equal("take-one-0001.abc", Path.GetFileName(first));
        Assert.Equal("take-one-0002.abc", Path.GetFileName(second));
        Assert.Equal("X:1\n\"C\"C|\n", File.ReadAllText(first!));
        Assert.Equal("X:1\nC|\n", File.ReadAllText(Path.Combine(_folder, "take-one-0001.melody.abc")));
        Assert.True(File.Exists(Path.Combine(_folder, "take-one-0002.melody.abc")));
        Assert.Equal(("3", "false", "12.5"), (artifact.Meta["windows"], artifact.Meta["truncated"], artifact.Meta["seconds"]));
        Assert.DoesNotContain("warning", artifact.Meta.Keys);
    }

    [Fact]
    public void ATruncatedTranscriptionSaysSoInTheFooter()
    {
        GeneratedArtifact artifact = GenerationDispatch.ScoreArtifact(Score(truncated: true), "song.wav", json: false);

        Assert.Equal("true", artifact.Meta["truncated"]);
        Assert.Contains("cut", artifact.Meta["warning"]);
    }

    [Fact]
    public void TheJsonOutputHoldsEverythingAndTheScoresAreStillFiles()
    {
        GeneratedArtifact artifact = GenerationDispatch.ScoreArtifact(Score(truncated: true), "song.wav", json: true);

        using JsonDocument document = JsonDocument.Parse(artifact.Text!);
        JsonElement root = document.RootElement;
        Assert.Equal("X:1\n\"C\"C|\n", root.GetProperty("fullAbc").GetString());
        Assert.Equal("X:1\nC|\n", root.GetProperty("melodyAbc").GetString());
        Assert.Equal(12.5, root.GetProperty("duration").GetDouble());
        Assert.Equal(3, root.GetProperty("windowCount").GetInt32());
        Assert.True(root.GetProperty("truncated").GetBoolean());
        string? written = ArtifactWriter.Write(artifact, _folder, "ignored", force: true);
        Assert.EndsWith(".json", written);
        Assert.Equal("X:1\n\"C\"C|\n", File.ReadAllText(Path.Combine(_folder, "song-0001.abc")));
        Assert.Equal("X:1\nC|\n", File.ReadAllText(Path.Combine(_folder, "song-0001.melody.abc")));
    }
}
