using System.Reflection;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Exercise speech placement, preflight and the preview shape without a backend or a model.</summary>
[Collection("DownloadPermission")]
public sealed class SpeechMemoryCliTests
{
    private static T Parse<T>(string command, params string[] args) where T : CommandSettings, new()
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

    [Fact]
    public void AudioBreakdownDistinguishesMappingsFromTheColdPrivateBuffer()
    {
        AudioMemoryPlan audio = new("cpu", false, 0, 42, 0, 101, 101, null, 0, null, 0, null, 0) { SourceBufferBytes = 59 };
        string[] lines = [.. MemoryPlanCommand.DescribeAudio(audio)];
        Assert.Equal(2, lines.Length);
        Assert.Contains("101 B additional private RAM", lines[0]);
        Assert.Contains("commit is unknown", lines[0]);
        Assert.Contains("0 B mapped and 42 B private", lines[1]);
        Assert.Contains("59 B", lines[1]);
    }

    [Fact]
    public void VerboseSpeechPreviewShowsTheFrameBudgetAndOnlyNewAllocations()
    {
        AudioMemoryPlan audio = new("cpu", false, 1000, 200, 100, 500, 500, 500, 0, null, 0, null, 0)
        {
            VoiceBytes = 64, LoadScratchBytes = 300, SpeechFrames = 41, ReclaimableHostBytes = 58,
        };
        string cold = string.Join('\n', MemoryPlanCommand.DescribeAudio(audio));
        Assert.Contains("300 B of scratch", cold);
        Assert.Contains("64 B of additional RAM", cold);
        Assert.Contains("41 frames", cold);
        Assert.Contains("58 B of private RAM, excluded from free memory", cold);
        string warm = string.Join('\n', MemoryPlanCommand.DescribeAudio(audio with { Cached = true, RequiredHostBytes = 100, VoiceBytes = 0 }));
        Assert.DoesNotContain("scratch", warm);
        Assert.DoesNotContain("selected voice", warm);
        Assert.Contains("41 frames", warm);
    }

    [Fact]
    public void SpeakAndPlanCarryVoiceAndTheSameDeviceAndMemoryControls()
    {
        string[] options = ["-m", "pockettts", "-b", "cuda", "--voice", "alba", "--devices", "cuda:3",
            "--multi-gpu", "off", "--retention", "unload", "--ram-limit", "4GiB", "--vram-reserve", "512MiB"];
        SpeechCommand.Settings speak = Parse<SpeechCommand.Settings>("speak", ["hello", .. options]);
        SpeechRequest request = GenerationDispatch.BuildSpeechRequest(speak.Text, SpeechCommand.BuildParameters(speak));
        MemoryEstimateRequest plan = Parse<MemoryPlanCommand.Settings>("plan", ["--modality", "speech", .. options]).Estimate();
        (int? gpu, EngineOptions? engine) = PlacementCli.Build(speak, speak.Backend);
        Assert.Null(gpu);
        Assert.Equal("alba", request.Voice);
        Assert.Equal(request.Voice, plan.Voice);
        foreach (MemoryPolicy? memory in new[] { request.Memory, engine?.Memory, plan.Memory })
        {
            Assert.NotNull(memory);
            Assert.Equal("cuda:3", Assert.Single(memory.Devices!));
            Assert.Equal("off", memory.MultiGpu);
            Assert.Equal("unload", memory.Retention);
            Assert.Equal("4GiB", memory.RamLimit);
            Assert.Equal("512MiB", memory.VramReserve);
        }
    }

    [Fact]
    public void SpeechPreviewKeepsTheUtteranceSeparateFromChatParameters()
    {
        const string utterance = "Prêt.  Ready.";
        string[] options = ["--modality", "speech", "-m", "kyutaitts", "--voice", "voice-donations/0a67_enhanced.wav"];
        MemoryEstimateRequest plan = Parse<MemoryPlanCommand.Settings>("plan", [utterance, .. options]).Estimate();
        Assert.Equal(utterance, plan.SpeechText);
        Assert.Equal("voice-donations/0a67_enhanced.wav", plan.Voice);
        Assert.Null(plan.Text);
        Assert.Null(Parse<MemoryPlanCommand.Settings>("plan", options).Estimate().SpeechText);
        Assert.Throws<ArgumentException>(() => Parse<MemoryPlanCommand.Settings>("plan", [utterance, .. options, "--max-tokens", "8"]).Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Transcribe, Prompt = utterance }.Estimate());
        MemoryEstimateRequest chat = new MemoryPlanCommand.Settings { Prompt = utterance }.Estimate();
        Assert.NotNull(chat.Text);
        Assert.Null(chat.SpeechText);
    }

    [Fact]
    public void ExplicitShardAndVoiceSurviveWhileOmittedControlsStayOnAuto()
    {
        SpeechCommand.Settings settings = Parse<SpeechCommand.Settings>("speak", "hello", "--voice", "alba",
            "--gpu", "1", "--lm-shard-gpu", "3", "--devices", "cuda:1,cuda:3", "--multi-gpu", "on");
        Assert.Equal(1, settings.Gpu);
        Assert.Equal(3, settings.LmShardGpu);
        SpeechRequest request = GenerationDispatch.BuildSpeechRequest(settings.Text, SpeechCommand.BuildParameters(settings));
        Assert.Equal(new[] { "cuda:1", "cuda:3" }, request.Memory!.Devices);
        Assert.Equal("on", request.Memory.MultiGpu);
        Assert.Equal("alba", request.Voice);
        SpeechCommand.Settings defaults = new();
        Assert.Null(PlacementCli.Build(defaults, defaults.Backend).Options);
        Assert.Null(GenerationDispatch.BuildSpeechRequest("hello", SpeechCommand.BuildParameters(defaults)).Memory);
        Assert.Null(new MemoryPlanCommand.Settings { Modality = Modality.Speech }.Estimate().Voice);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Text, Voice = "x" }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Speech, ModelPath = "x" }.Estimate());
    }

    [Fact]
    public async Task DispatchReusesTheValidatedRequestEvenAfterTheReferenceIsGone()
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, [1, 2, 3]);
            ParamState parameters = SpeechCommand.BuildParameters(new() { Reference = path, Retention = "unload" });
            ModelSpec spec = new() { Requested = "fixture", Modality = Modality.Speech };
            using IInferenceEngine engine = DispatchProxy.Create<IInferenceEngine, SpeechProbe>();
            ISpeechService speech = DispatchProxy.Create<ISpeechService, SpeechProbe>();
            ((SpeechProbe)(object)engine).Service = speech;
            SpeechProbe recorder = (SpeechProbe)(object)speech;
            GenerationDispatch.Validate(engine, spec, "hello", parameters, out SpeechRequest? prepared);
            Assert.NotNull(prepared);
            Assert.Same(prepared, recorder.Validated);
            Assert.Equal("unload", prepared.Memory!.Retention);
            Assert.Equal(new byte[] { 1, 2, 3 }, prepared.Reference!.Data);
            File.Delete(path);
            await GenerationDispatch.RunAsync(engine, spec, "hello", parameters, null, true, prepared, CancellationToken.None);
            Assert.Same(prepared, recorder.Rendered);
        }
        finally { File.Delete(path); }
    }

    public class SpeechProbe : DispatchProxy
    {
        internal ISpeechService? Service;
        internal SpeechRequest? Validated;
        internal SpeechRequest? Rendered;

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            switch (method?.Name)
            {
                case "get_Speech": return Service;
                case "Dispose": return null;
                case nameof(ISpeechService.Validate):
                    Validated = (SpeechRequest)args![1]!;
                    return null;
                case nameof(ISpeechService.SynthesizeAsync):
                    Rendered = (SpeechRequest)args![1]!;
                    return Task.FromResult(new AudioResult { Data = [1] });
                default: throw new NotSupportedException(method?.Name);
            }
        }
    }
}
