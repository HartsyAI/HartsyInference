using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Exercise command parsing and request transport without opening a compute backend.</summary>
[Collection("DownloadPermission")]
public sealed class MusicMemoryCliTests
{
    [Fact]
    public void MusicPlanUsesGenerationDurationAndGuidanceWithoutOpeningModels()
    {
        MemoryPlanCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<MemoryPlanCommand.Settings>("plan", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        Assert.Equal(0, app.Run(["plan", "-m", "musicgen", "--modality", "music", "--duration", "7",
            "--cfg-scale", "1", "--backend", "cpu", "--ram-limit", "4GiB"]));
        MemoryEstimateRequest estimate = parsed!.Estimate();
        MusicCommand.Settings generate = new() { Duration = 7, CfgScale = 1, RamLimit = "4GiB" };
        MusicRequest request = GenerationDispatch.BuildMusicRequest("test", MusicCommand.BuildParameters(generate));
        Assert.Equal(request.Duration, estimate.Duration);
        Assert.Equal(request.CfgScale, estimate.CfgScale);
        Assert.Equal(request.Memory?.RamLimit, estimate.Memory?.RamLimit);
        MemoryEstimateRequest omitted = new MemoryPlanCommand.Settings { Modality = Modality.Music }.Estimate();
        Assert.Null(omitted.Duration);
        Assert.Null(omitted.CfgScale);

        MusicWorkspaceBudget music = new(2, 128, 4096, 8192, "Decoder");
        Assert.Contains("cold load", MemoryPlanCommand.DescribeMusic(music));
        Assert.DoesNotContain("assumed", MemoryPlanCommand.DescribeMusic(music));
        string warm = MemoryPlanCommand.DescribeMusic(music with { Cached = true, AssumedDefaults = true });
        Assert.Contains("resident weights", warm);
        Assert.Contains("recipe defaults assumed", warm);
    }

    [Fact]
    public void OmittedControlsLeaveMusicAndScoreOnAuto()
    {
        MusicCommand.Settings music = new();
        MusicRequest request = GenerationDispatch.BuildMusicRequest("test", MusicCommand.BuildParameters(music));
        Assert.Null(request.Memory);
        Assert.Null(PlacementCli.Build(music, music.Backend).Options);
        Assert.Null(ScoreBudgetCommand.BuildRequest(new(), "").Memory);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GenerationAndScoreCarryTheSameControlsAlongsideExistingPlacement(bool scoreOnly)
    {
        MusicCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<MusicCommand.Settings>("music", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        List<string> args =
        [
            "music", "test", "-m", "yue2", "--gpu", "3", "--lm-shard-gpu", "5", "--devices", "cuda:3, cuda:5",
            "--multi-gpu", "on", "--cpu-offload", "on", "--storage-offload", "auto", "--retention", "unload",
            "--ram-limit", "24GiB", "--ram-reserve", "2GiB", "--vram-limit", "7GiB", "--vram-reserve", "512MiB",
        ];
        if (scoreOnly) args.Add("--score-only");
        Assert.Equal(0, app.Run([.. args]));
        Assert.NotNull(parsed);
        Assert.Equal(3, parsed.Gpu);
        Assert.Equal(5, parsed.LmShardGpu);
        ParamState parameters = MusicCommand.BuildParameters(parsed);
        Assert.Equal(scoreOnly, parameters.GetBool("score-only", false));
        MusicRequest request = GenerationDispatch.BuildMusicRequest(parsed.Prompt, parameters);
        MemoryPolicy policy = Assert.IsType<MemoryPolicy>(request.Memory);
        Assert.Equal(new[] { "cuda:3", "cuda:5" }, policy.Devices);
        Assert.Equal("on", policy.MultiGpu);
        Assert.Equal("on", policy.CpuOffload);
        Assert.Equal("auto", policy.StorageOffload);
        Assert.Equal("unload", policy.Retention);
        Assert.Equal("24GiB", policy.RamLimit);
        Assert.Equal("2GiB", policy.RamReserve);
        Assert.Equal("7GiB", policy.VramLimit);
        Assert.Equal("512MiB", policy.VramReserve);
    }

    [Fact]
    public void ScoreBudgetUsesTheSamePolicyForTheRequestAndEngine()
    {
        ScoreBudgetCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<ScoreBudgetCommand.Settings>("budget", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        Assert.Equal(0, app.Run(["budget", "test.abc", "--lyrics", "test", "--devices", "cuda:3", "--retention", "unload"]));
        Assert.NotNull(parsed);
        MusicRequest request = ScoreBudgetCommand.BuildRequest(parsed, "fixture");
        Assert.Equal("test", request.Prompt);
        Assert.Equal("fixture", request.Yue2Abc);
        Assert.Equal("unload", request.Memory?.Retention);
        (int? gpu, EngineOptions? options) = PlacementCli.Build(parsed, parsed.Backend);
        Assert.Null(gpu);
        Assert.Equal(JsonSerializer.Serialize(request.Memory), JsonSerializer.Serialize(options?.Memory));
    }

    [Fact]
    public void BatchKeepsItsEnginePolicyAndDoesNotForceOrdinalZero()
    {
        MusicCommand.Settings settings = new() { Backend = "cuda", Devices = "cuda:3", MultiGpu = "off", Batch = "songs.jsonl" };
        MusicRequest defaults = GenerationDispatch.BuildMusicRequest("", MusicCommand.BuildParameters(settings));
        IReadOnlyList<MusicBatchSong> songs = MusicBatchFile.Parse(
        [
            """{"prompt":"first"}""",
            """{"prompt":"second","memory":{"retention":"unload"}}""",
            """{"prompt":"third"}""",
        ], defaults, out IReadOnlyList<string> errors);
        Assert.Empty(errors);
        Assert.Equal("off", songs[0].Request.Memory?.MultiGpu);
        Assert.Equal("unload", songs[1].Request.Memory?.Retention);
        Assert.Null(songs[2].Request.Memory?.Retention);
        Assert.Equal("off", songs[2].Request.Memory?.MultiGpu);
        (int? gpu, EngineOptions? options) = PlacementCli.Build(settings, settings.Backend);
        Assert.Null(gpu);
        Assert.Equal("off", options?.Memory?.MultiGpu);
        using InferenceEngine engine = CommandRunner.CreateEngine(settings.Backend, gpu, options);
        Assert.Equal("cuda:3", engine.BackendSelector);
        Assert.Throws<ArgumentException>(() => CommandRunner.CreateEngine(settings.Backend, 0, options));
    }

    [Fact]
    public void InvalidBudgetIsRejectedBeforeBackendCreation()
    {
        MusicCommand.Settings settings = new() { RamReserve = "bad-size", Backend = "cpu" };
        ArgumentException error = Assert.Throws<ArgumentException>(() => PlacementCli.Build(settings, settings.Backend));
        Assert.Contains("bad-size", error.Message);
    }
}
