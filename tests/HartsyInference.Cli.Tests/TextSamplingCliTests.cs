using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Exercise the actual CLI bindings without invoking model resolution or opening a backend.</summary>
public sealed class TextSamplingCliTests
{
    [Theory]
    [InlineData("none", 0.0)]
    [InlineData("medium", 0.7)]
    [InlineData("0.123", 0.123)]
    public void InklingEffortReachesTheEngine(string option, double level)
    {
        string[] args = ["hello", "--reasoning-effort", option];
        TextRequest request = Generation(Parse<TextCommand.Settings>("text", args));
        Assert.Equal(level, request.InklingReasoningEffort);
        Assert.Null(request.ReasoningEffort);
        Assert.Equal(level, Parse<MemoryPlanCommand.Settings>("plan", args).Estimate().Text!.InklingReasoningEffort);
    }

    [Fact]
    public void SpeculativeDecodeRequestsGreedyVerificationForGenerationAndPlanning()
    {
        string[] args = ["hello", "--temperature", "0.8", "--speculative-decode"];
        TextRequest generation = Generation(Parse<TextCommand.Settings>("text", args));
        TextRequest preview = Parse<MemoryPlanCommand.Settings>("plan", args).Estimate().Text!;
        foreach (TextRequest request in new[] { generation, preview })
        {
            Assert.True(request.SpeculativeDecode);
            Assert.True(request.Greedy);
            Assert.Equal(0d, request.Temperature);
            Assert.Null(request.GraphDecode);
        }
        Assert.Null(Generation(new TextCommand.Settings { Prompt = "hello" }).SpeculativeDecode);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LiveSessionsForwardPlacementAndRetention(bool unload)
    {
        ParamState parameters = new(Modality.Text) { Memory = new MemoryPolicy { RamLimit = "8GiB" } };
        parameters.Put("placement", "split");
        parameters.Put("always-free-memory", unload ? "true" : "false");
        parameters.Put("cache-weight-casts", "false");
        RealtimeVlmRequest live = RealtimeDispatch.BuildRequest("watch", parameters);
        Assert.Equal("split", live.Placement);
        Assert.Equal(unload ? (bool?)true : null, live.AlwaysFreeMemory);
        Assert.False(live.CacheWeightCasts);
        Assert.Same(parameters.Memory, live.Memory);
    }

    [Fact]
    public void TranscriptionPreviewAndExecutionShareDeviceLimits()
    {
        string[] controls = ["--devices", "cuda:1,cuda:2", "--primary-device", "cuda:2", "--vram-limit", "8GiB", "--vram-reserve", "512MiB"];
        TranscribeCommand.Settings run = Parse<TranscribeCommand.Settings>("transcribe", ["test.wav", .. controls]);
        MemoryPlanCommand.Settings plan = Parse<MemoryPlanCommand.Settings>("plan", ["--modality", "transcribe", .. controls]);
        MemoryPolicy actual = run.DevicePolicy();
        MemoryPolicy forecast = plan.Estimate().Memory!;
        Assert.Equal(actual.Devices, forecast.Devices);
        Assert.Equal(actual.PrimaryDevice, forecast.PrimaryDevice);
        Assert.Equal(actual.VramLimit, forecast.VramLimit);
        Assert.Equal(actual.VramReserve, forecast.VramReserve);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Transcribe, ModelPath = "other",
        }.Estimate());
    }

    [Fact]
    public void MeshPreviewForwardsGenerationGridAndDefaults()
    {
        ThreeDCommand.Settings run = Parse<ThreeDCommand.Settings>("3d", ["image.png", "--grid", "256"]);
        MemoryEstimateRequest estimate = Parse<MemoryPlanCommand.Settings>("plan",
            ["--modality", "mesh", "--grid", "256", "--ram-limit", "8GiB"]).Estimate();
        Assert.Equal(256, run.Grid);
        Assert.Equal(run.Grid, estimate.GridResolution);
        Assert.Equal("8GiB", estimate.Memory!.RamLimit);
        Assert.Equal(0, new MemoryPlanCommand.Settings { Modality = Modality.Mesh }.Estimate().GridResolution);
        Assert.Equal(0, new MemoryPlanCommand.Settings { Modality = Modality.Mesh, Grid = 0 }.Estimate().GridResolution);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Grid = 256 }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Mesh, Grid = -1 }.Estimate());
    }

    [Fact]
    public void VideoPreviewForwardsTheSameSwapModelOptionAsGeneration()
    {
        MemoryPlanCommand.Settings video = Parse<MemoryPlanCommand.Settings>("plan",
            ["--modality", "video", "--width", "832", "--height", "480", "--swap-model", "low.safetensors",
                "--init-width", "800", "--init-height", "600", "--video-resolution", "Image"]);
        Assert.Equal("low.safetensors", video.Estimate().VideoSwapModel);
        Assert.Equal(800, video.Estimate().VideoInput!.Width);
        Assert.Equal(600, video.Estimate().VideoInput!.Height);
        Assert.Equal("Image", video.Estimate().VideoInput!.Resolution);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Video, Height = 480, Width = 832, InitWidth = 32,
        }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { SwapModel = "low" }.Estimate());
    }

    [Fact]
    public void TextStreamingBudgetMatchesThePreviewAndPreservesExplicitLimits()
    {
        string[] args = ["hello", "--text-streaming-budget", "16GiB", "--device", "cuda:2", "--devices", "cuda:2,cuda:0",
            "--ram-limit", "12GiB", "--storage-offload", "off"];
        TextCommand.Settings text = Parse<TextCommand.Settings>("text", args);
        MemoryPlanCommand.Settings plan = Parse<MemoryPlanCommand.Settings>("plan", args);
        MemoryEstimateRequest request = plan.Estimate(out EngineOptions? preview);
        Assert.Equal("cuda:2", text.Device);
        Assert.Equal(text.Device, request.Text!.Device);
        Assert.Equal("12GiB", request.Text.Memory!.RamLimit);
        foreach (EngineOptions options in new[] { text.MemoryOptions()!, preview! })
        {
            Assert.Equal(16L << 30, options.Hy4FlashStreamingBudgetBytes);
            Assert.Equal(16L << 30, options.Ling33FlashStreamingBudgetBytes);
            Assert.Equal(16L << 30, options.Glm54StreamingBudgetBytes);
            Assert.Equal("12GiB", options.Memory!.RamLimit);
            Assert.Equal("off", options.Memory.StorageOffload);
            Assert.Equal(new[] { "cuda:2", "cuda:0" }, options.Memory.Devices);
        }
    }

    [Fact]
    public void TextStreamingBudgetIsOptInAndDoesNotInventAConversation()
    {
        Assert.Null(new TextCommand.Settings().MemoryOptions());
        Assert.Null(new MemoryPlanCommand.Settings().Estimate(out EngineOptions? defaults).Text);
        Assert.Null(defaults);
        EngineOptions capped = new TextCommand.Settings { RamLimit = "16GiB" }.MemoryOptions()!;
        Assert.Null(capped.Hy4FlashStreamingBudgetBytes);
        Assert.Null(capped.Ling33FlashStreamingBudgetBytes);
        Assert.Null(capped.Glm54StreamingBudgetBytes);
        MemoryPlanCommand.Settings plan = Parse<MemoryPlanCommand.Settings>("plan", ["--text-streaming-budget", "16384MiB"]);
        Assert.Null(plan.Estimate(out EngineOptions? streaming).Text);
        Assert.Equal(16L << 30, streaming!.Glm54StreamingBudgetBytes);
        Assert.Null(streaming.Memory);
        ArgumentException error = Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Speech, TextStreamingBudget = "1GiB",
        }.Estimate());
        Assert.Contains("--text-streaming-budget", error.Message);
    }

    [Theory]
    [InlineData("auto")]
    [InlineData("")]
    [InlineData("0MiB")]
    [InlineData("16GB")]
    public void InvalidTextStreamingBudgetsAreRejectedOnBothPaths(string value)
    {
        Assert.Throws<ArgumentException>(() => new TextCommand.Settings { TextStreamingBudget = value }.MemoryOptions());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { TextStreamingBudget = value }.Estimate());
    }

    [Fact]
    public void TextAndPreviewForwardExpertPrefetchEvenWithoutAPrompt()
    {
        foreach (string value in new[] { "auto", "on", "off" })
        {
            string[] args = ["hello", "--prefetch", value];
            Assert.Equal(value, Generation(Parse<TextCommand.Settings>("text", args)).Memory!.Prefetch);
            Assert.Equal(value, Parse<MemoryPlanCommand.Settings>("plan", args).Estimate().Text!.Memory!.Prefetch);
            Assert.Equal(value, new MemoryPlanCommand.Settings { Prefetch = value }.Estimate().Memory!.Prefetch);
        }
        Assert.Null(new TextCommand.Settings().Policy());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Prefetch = "off", Modality = Modality.Mesh }.Estimate());
    }

    [Fact]
    public void PreviewAndGenerationBindTheSameSamplerFlags()
    {
        string[] args = ["hello", "--temperature", "0.75", "--top-p", "0.9", "--top-k", "40", "--min-p", "0.05",
            "--repetition-penalty", "1.25", "--presence-penalty", "0.5", "--frequency-penalty", "0.125",
            "--repeat-last-n", "32", "--seed", "123"];
        TextCommand.Settings text = Parse<TextCommand.Settings>("text", args);
        MemoryPlanCommand.Settings plan = Parse<MemoryPlanCommand.Settings>("plan", args);
        foreach (TextRequest request in new[] { Generation(text), plan.Estimate().Text! })
        {
            Assert.Equal(0.75, request.Temperature);
            Assert.Equal(0.9, request.TopP);
            Assert.Equal(40, request.TopK);
            Assert.Equal(0.05, request.MinP);
            Assert.Equal(1.25, request.RepetitionPenalty);
            Assert.Equal(0.5, request.PresencePenalty);
            Assert.Equal(0.125, request.FrequencyPenalty);
            Assert.Equal(32, request.PenaltyLastN);
            Assert.Equal(123L, request.Seed);
            Assert.False(request.Greedy);
            Assert.Null(request.GraphDecode);
        }
    }

    [Theory]
    [InlineData(null, false, false)]
    [InlineData(0f, false, true)]
    [InlineData(-1f, false, true)]
    [InlineData(null, true, true)]
    [InlineData(0.75f, true, true)]
    public void GreedyAndGraphChoicesPreserveGenerationSemantics(float? temperature, bool graph, bool greedy)
    {
        TextCommand.Settings text = new() { Prompt = "hello", Temperature = temperature, GraphDecode = graph };
        MemoryPlanCommand.Settings plan = new() { Prompt = "hello", Temperature = temperature, GraphDecode = graph };
        TextRequest expected = Generation(text);
        TextRequest actual = plan.Estimate().Text!;
        Assert.Equal(expected.Temperature, actual.Temperature);
        Assert.Equal(expected.Greedy, actual.Greedy);
        Assert.Equal(expected.GraphDecode, actual.GraphDecode);
        Assert.Equal(greedy, actual.Greedy);
        if (graph) Assert.Equal(0d, actual.Temperature);
        else if (!temperature.HasValue) Assert.Null(actual.Temperature);
        Assert.Null(actual.TopK);
        Assert.Null(actual.TopP);
        Assert.Null(actual.MinP);
        Assert.Equal(-1L, actual.Seed);
    }

    [Fact]
    public void SamplerOnlyPlanPreservesAnUnspecifiedPromptAndRejectsOtherModalities()
    {
        Assert.Null(Parse<MemoryPlanCommand.Settings>("plan", ["-m", "model.gguf"]).Estimate().Text);
        TextRequest graph = Parse<MemoryPlanCommand.Settings>("plan", ["--graph-decode", "--temperature", "0.75"]).Estimate().Text!;
        Assert.True(graph.GraphDecode);
        Assert.True(graph.Greedy);
        Assert.Equal(0d, graph.Temperature);
        TextRequest request = new MemoryPlanCommand.Settings { TopK = 0, RepeatLastN = 0 }.Estimate().Text!;
        Assert.Empty(request.Messages);
        Assert.Equal(0, request.TopK);
        Assert.Equal(0, request.PenaltyLastN);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Image, Width = 64, Height = 64, Temperature = 0,
        }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Mesh, GraphDecode = true }.Estimate());
    }

    private static TextRequest Generation(TextCommand.Settings settings)
    {
        ParamState parameters = new(Modality.Text) { Memory = settings.Policy() };
        settings.PutSampling(parameters);
        return GenerationDispatch.BuildTextRequest(parameters, settings.Prompt, false);
    }

    private static T Parse<T>(string command, string[] args) where T : CommandSettings, new()
    {
        T? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<T>(command, (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        Assert.Equal(0, app.Run([command, .. args]));
        return Assert.IsType<T>(parsed);
    }
}
