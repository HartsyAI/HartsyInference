using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Infra;
using HartsyInference.Cli.Repl;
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

    /// <summary>Types the lines into a REPL session; its console is the captured one.</summary>
    private static string RunRepl(params string[] lines)
    {
        using StringWriter writer = new();
        IAnsiConsole console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(writer), Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 400;
        IAnsiConsole previousConsole = AnsiConsole.Console;
        TextReader previousIn = Console.In;
        AnsiConsole.Console = console;
        Console.SetIn(new StringReader(string.Join("\n", lines) + "\n"));
        try
        {
            using IDisposable? noDownloads = ModelAcquisition.RefuseAtStart(canAsk: false);
            using ReplSession session = new();
            session.Run();
            return writer.ToString();
        }
        finally
        {
            Console.SetIn(previousIn);
            AnsiConsole.Console = previousConsole;
        }
    }

    [Fact]
    public void ADurationPastTheLimitIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;
        (int code, string output) = RunMusic("la la la", "-m", "yue", "-d", "400");

        Assert.NotEqual(0, code);
        Assert.Contains("300", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void AScoreOnlyRunOnAFamilyWithoutAScoreIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;
        (int code, string output) = RunMusic("la la la", "-m", "musicgen", "--score-only");

        Assert.NotEqual(0, code);
        Assert.Contains("plans no score", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void ABadPlanningModeIsRefusedBeforeTheModelIsOffered()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;
        (int code, string output) = RunMusic("la la la", "-m", "yue2", "--cot", "sideways");

        Assert.NotEqual(0, code);
        Assert.Contains("sideways", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void ARequestThatPassesTheChecksDoesReachTheFetchStep()
    {
        int fetchesBefore = ModelAcquisition.FetchSteps;

        // A placed file that is no checkpoint: the run ends at the load, also on a machine that has the weights.
        string file = Path.GetTempFileName();
        try
        {
            RunMusic("la la la", "-m", "yue2", "--model-path", file, "-d", "5");
        }
        finally
        {
            File.Delete(file);
        }

        Assert.Equal(fetchesBefore + 1, ModelAcquisition.FetchSteps);
    }

    [Fact]
    public void TheReplRefusesADurationPastTheLimitBeforeTheModelIsOffered()
    {
        if (!Console.IsInputRedirected)
        {
            return;   // a session on a real terminal reads the keyboard, not the lines a test types
        }
        int fetchesBefore = ModelAcquisition.FetchSteps;

        string output = RunRepl("/backend cpu", "/music", "/model yue", "/set duration 400", "la la la", "/quit");

        Assert.Contains("300", output);
        Assert.DoesNotContain("Download", output, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(fetchesBefore, ModelAcquisition.FetchSteps);
    }
}
