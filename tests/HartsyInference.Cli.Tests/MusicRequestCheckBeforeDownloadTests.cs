using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Infra;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>A music request the model cannot run is refused before the model is offered for download, not after it was fetched.</summary>
[Collection("DownloadPermission")]
public sealed class MusicRequestCheckBeforeDownloadTests
{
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
            // Nobody can say yes to a download here, so a check that came too late would end in a refused download, not in the limit.
            using IDisposable? noDownloads = ModelAcquisition.RefuseAtStart(canAsk: false);
            return (app.Run(["music", .. args, "-b", "cpu", "-q"]), writer.ToString());
        }
        finally
        {
            AnsiConsole.Console = previous;
        }
    }

    [Fact]
    public void ADurationPastTheLimitIsRefusedBeforeTheModelIsOffered()
    {
        (int code, string output) = RunMusic("la la la", "-m", "yue", "-d", "400");

        Assert.NotEqual(0, code);
        Assert.Contains("300", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void AScoreOnlyRunOnAFamilyWithoutAScoreIsRefusedBeforeTheModelIsOffered()
    {
        (int code, string output) = RunMusic("la la la", "-m", "musicgen", "--score-only");

        Assert.NotEqual(0, code);
        Assert.Contains("plans no score", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ABadPlanningModeIsRefusedBeforeTheModelIsOffered()
    {
        (int code, string output) = RunMusic("la la la", "-m", "yue2", "--cot", "sideways");

        Assert.NotEqual(0, code);
        Assert.Contains("sideways", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
    }
}
