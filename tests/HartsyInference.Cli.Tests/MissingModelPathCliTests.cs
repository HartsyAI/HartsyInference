using HartsyInference.Cli.Commands;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>--model-path</c> with a file that does not exist ends the command with an error that names it, before any engine is built.</summary>
public sealed class MissingModelPathCliTests
{
    [Fact]
    public void ImageWithAMissingModelPathFailsAndNamesIt()
    {
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors");
        using StringWriter writer = new();
        IAnsiConsole console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(writer), Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 400;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.ConfigureConsole(console);
            config.AddCommand<ImageCommand>("image");
        });

        int code = app.Run(["image", "a fox", "-m", "ideogram4", "--model-path", missing, "-b", "cpu"]);

        Assert.NotEqual(0, code);
        Assert.Contains(Path.GetFileName(missing), writer.ToString());
    }
}
