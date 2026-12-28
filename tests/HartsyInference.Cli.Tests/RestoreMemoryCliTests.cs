using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

public sealed class RestoreMemoryCliTests
{
    [Fact]
    public void RestoreParsesDeviceAndCpuPermissionsWithNoDefaultArea()
    {
        Assert.Null(new RestoreCommand.Settings().Policy());
        RestoreCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<RestoreCommand.Settings>("restore", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        Assert.Equal(0, app.Run(["restore", "fixture.png", "--devices", "cuda:0,cuda:1", "--primary-device", "cuda:1",
            "--restore-device", "cuda:1", "--cpu-offload", "off", "--cpu-fallback", "off", "--cpu-compute", "off"]));
        Assert.NotNull(parsed);
        ParamState parameters = new(Modality.Restore) { Memory = parsed.Policy() };
        parameters.PutIfSet("restore-device", parsed.RestoreDevice);
        RestoreRequest request = GenerationDispatch.BuildRestoreRequest(parameters, chained: false);
        Assert.Null(request.TargetWidth);
        Assert.Null(request.TargetHeight);
        Assert.Equal("cuda:1", request.Device);
        Assert.Equal("cuda:1", request.Memory!.PrimaryDevice);
        Assert.Equal(new[] { "cuda:0", "cuda:1" }, request.Memory.Devices);
        Assert.Equal("off", request.Memory.CpuOffload);
        Assert.Equal("off", request.Memory.CpuFallback);
        Assert.Equal("off", request.Memory.CpuCompute);
    }

    [Fact]
    public void ChainedRestoreUsesOnlyItsOwnDimensionsAndTheSelectedDevice()
    {
        ParamState parameters = new(Modality.Video);
        parameters.Put("width", "512");
        parameters.Put("height", "384");
        parameters.Put("seed", "32");
        parameters.Put("restore-device", "cuda:1");
        RestoreRequest automatic = GenerationDispatch.BuildRestoreRequest(parameters, chained: true);
        Assert.Null(automatic.TargetWidth);
        Assert.Null(automatic.TargetHeight);
        Assert.Null(automatic.Seed);
        Assert.Equal("cuda:1", automatic.Device);
        parameters.Put("restore-width", "1024");
        RestoreRequest explicitWidth = GenerationDispatch.BuildRestoreRequest(parameters, chained: true);
        Assert.Equal(1024, explicitWidth.TargetWidth);
        Assert.Null(explicitWidth.TargetHeight);
    }

    [Fact]
    public void ChainedRestoreRejectsUnsupportedLimitsBeforeVideoAcquisition()
    {
        ModelSpec video = new() { Requested = "fixture", Modality = Modality.Video };
        ParamState parameters = new(Modality.Video);
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { RamLimit = "8GiB" } });
        GenerationDispatch.Validate(engine, video, "", parameters);
        parameters.Put("restore", "seedvr2-3b");
        Assert.Throws<NotSupportedException>(() => GenerationDispatch.Validate(engine, video, "", parameters));
    }

    [Fact]
    public void ChainedRestoreValidatesItsOwnDeviceAgainstTheVideoEngineAllowlist()
    {
        ModelSpec video = new() { Requested = "fixture", Modality = Modality.Video };
        ParamState parameters = new(Modality.Video);
        parameters.Put("restore", "seedvr2-3b");
        parameters.Put("restore-device", "cuda:1");
        using InferenceEngine engine = new("cuda:0", new EngineOptions { Memory = new MemoryPolicy { Devices = ["cuda:0"] } });
        Assert.Throws<ArgumentException>(() => GenerationDispatch.Validate(engine, video, "", parameters));
    }
}
