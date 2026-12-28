using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

[Collection("DownloadPermission")]
public sealed class MeshMemoryCliTests
{
    [Fact]
    public void MeshPreviewPreservesAnExhaustedDeviceBudgetInJson()
    {
        MemoryFit exhausted = new()
        {
            Verdict = MemoryFitVerdict.Infeasible, DeviceCapacityBytes = 0, EffectiveTier = default, Reason = "No room",
        };
        JsonElement json = JsonSerializer.SerializeToElement(exhausted, MemoryJsonContext.Default.MemoryFit);
        Assert.Equal(0, json.GetProperty("deviceCapacityBytes").GetInt64());
        Assert.Equal(0, json.GetProperty("capacityBytes").GetInt64());
    }

    [Fact]
    public void MeshParsesHostBudgetsAlongsideTheDeviceBudgetUsedInPreview()
    {
        ThreeDCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<ThreeDCommand.Settings>("3d", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        int code = app.Run(["3d", "fixture.png", "--model", "hunyuan3d-mini", "--devices", "cuda:1",
            "--ram-limit", "12GiB", "--ram-reserve", "512MiB", "--vram-limit", "4GiB", "--vram-reserve", "1GiB"]);
        Assert.Equal(0, code);
        Assert.NotNull(parsed);
        MemoryPlanCommand.Settings preview = new()
        {
            Modality = Modality.Mesh, Devices = "cuda:1", RamLimit = "12GiB", RamReserve = "512MiB",
            VramLimit = "4GiB", VramReserve = "1GiB",
        };
        MemoryPolicy policy = Assert.IsType<MemoryPolicy>(preview.Estimate().Memory);
        Assert.Equal(policy.RamLimit, parsed.RamLimit);
        Assert.Equal(policy.RamReserve, parsed.RamReserve);
        Assert.Equal(policy.Devices, parsed.DevicePolicy().Devices);
        Assert.Equal(policy.VramLimit, parsed.VramLimit);
        Assert.Equal(policy.VramReserve, parsed.VramReserve);
        Assert.Null(new ThreeDCommand.Settings().RamLimit);
        Assert.Null(new ThreeDCommand.Settings().RamReserve);
    }

    [Theory]
    [InlineData("--ram-limit")]
    [InlineData("--ram-reserve")]
    public void MeshForwardsInvalidBudgetToTheEngineBeforeOpeningAnyWeights(string option)
    {
        using IDisposable offline = KnobProfile.Create("mesh-cli-offline").With(EngineKnobs.AllowDownloads, false).Push();
        using StringWriter writer = new();
        IAnsiConsole console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(writer), Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 400;
        DirectoryInfo fixture = Directory.CreateTempSubdirectory("mesh-cli-");
        IAnsiConsole previous = AnsiConsole.Console;
        AnsiConsole.Console = console;
        try
        {
            CommandApp app = new();
            app.Configure(config =>
            {
                config.Settings.StrictParsing = true;
                config.ConfigureConsole(console);
                config.AddCommand<ThreeDCommand>("3d");
            });
            int code = app.Run(["3d", "fixture.png", "--model", "hunyuan3d-mini", "--model-path", fixture.FullName,
                "--backend", "cpu", option, "bad-size"]);
            Assert.Equal(1, code);
            Assert.Contains("Invalid memory size 'bad-size'", writer.ToString());
        }
        finally
        {
            AnsiConsole.Console = previous;
            fixture.Delete();
        }
    }
}
