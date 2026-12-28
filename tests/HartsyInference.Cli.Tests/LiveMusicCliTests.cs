using System.Reflection;
using HartsyInference.Audio.Io;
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

/// <summary><c>hartsy live-music</c>: the flags become the request, the <c>--then</c> schedule lands at the frame it names, and the render is a
/// WAV of the asked length. Runs against a scripted stream, so it checks the wiring, not the model.</summary>
[Trait("Category", "Unit")]
public sealed class LiveMusicCliTests
{
    private const int Rate = 1000;
    private const int FrameSamples = 40;

    [Theory]
    [InlineData("15:a jazz piano trio", 15.0, "a jazz piano trio")]
    [InlineData("0.5: ambient electronic ", 0.5, "ambient electronic")]
    [InlineData("2:a: b", 2.0, "a: b")]
    public void AStyleChange_ParsesItsTimeAndText(string entry, double seconds, string prompt) =>
        Assert.Equal(new LiveMusicDispatch.StyleChange(seconds, prompt), LiveMusicDispatch.ParseChange(entry));

    [Theory]
    [InlineData("jazz")]
    [InlineData(":jazz")]
    [InlineData("-1:jazz")]
    [InlineData("x:jazz")]
    [InlineData("3:   ")]
    public void AMalformedStyleChange_IsRefused(string entry) =>
        Assert.Throws<ArgumentException>(() => LiveMusicDispatch.ParseChange(entry));

    [Fact]
    public void TheFlags_BecomeTheParameterBag_AndABadChangeIsRefusedBeforeAnyLoad()
    {
        LiveMusicCommand.Settings settings = new()
        {
            Style = "disco funk", Seconds = 12, Then = ["8:b", "4:a"], Seed = 5, Temperature = 0.7f, TopK = 20, StyleGuidance = 2f,
        };
        ParamState parameters = LiveMusicCommand.Parameters(settings);
        Assert.Null(parameters.Memory);
        Assert.Null(PlacementCli.Build(settings, settings.Backend).Options);
        Assert.Equal("12", parameters.Get("seconds"));
        Assert.Equal("5", parameters.Get("seed"));
        Assert.Equal("0.7", parameters.Get("temperature"));
        Assert.Equal("20", parameters.Get("top-k"));
        Assert.Equal("2", parameters.Get("style-guidance"));
        Assert.Equal([new LiveMusicDispatch.StyleChange(4, "a"), new LiveMusicDispatch.StyleChange(8, "b")],
            LiveMusicDispatch.Schedule(parameters));

        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new LiveMusicCommand.Settings { Then = ["soon:b"] }));
        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new LiveMusicCommand.Settings { Seconds = 0 }));
        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new LiveMusicCommand.Settings { Seconds = 3601 }));
        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new LiveMusicCommand.Settings { Then = ["1:a\n2:b"] }));
    }

    [Fact]
    public void OpeningAndPlanningCarryTheSameDeviceAllowlistAndMemoryPolicy()
    {
        LiveMusicCommand.Settings? open = null;
        MemoryPlanCommand.Settings? plan = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<LiveMusicCommand.Settings>("live-music", (_, settings) =>
            {
                open = settings;
                return 0;
            });
            config.AddDelegate<MemoryPlanCommand.Settings>("plan", (_, settings) =>
            {
                plan = settings;
                return 0;
            });
        });
        string[] flags = ["--model", "magenta-rt3", "--model-path", "local", "--devices", "cuda:3, cuda:1",
            "--multi-gpu", "off", "--retention", "keep", "--ram-limit", "8GiB", "--vram-reserve", "1GiB"];
        Assert.Equal(0, app.Run(["live-music", "--gpu", "3", .. flags]));
        Assert.Equal(0, app.Run(["plan", "--modality", "livemusic", .. flags]));
        Assert.NotNull(open);
        Assert.NotNull(plan);
        Assert.Equal(Modality.LiveMusic, plan.Modality);
        Assert.Equal(open.ModelPath, plan.ModelPath);
        (int? gpu, EngineOptions? options) = PlacementCli.Build(open, open.Backend);
        Assert.Equal(3, gpu);
        MemoryEstimateRequest estimate = plan.Estimate();
        Assert.Null(estimate.Text);
        Assert.Null(estimate.Duration);
        foreach (MemoryPolicy? policy in new[] { LiveMusicCommand.Parameters(open).Memory, options?.Memory, estimate.Memory })
        {
            Assert.NotNull(policy);
            Assert.Equal(new[] { "cuda:3", "cuda:1" }, policy.Devices);
            Assert.Equal("off", policy.MultiGpu);
            Assert.Equal("keep", policy.Retention);
            Assert.Equal("8GiB", policy.RamLimit);
            Assert.Equal("1GiB", policy.VramReserve);
        }
    }

    [Fact]
    public void UnsupportedStageOptionsAndTextPreviewsAreRefusedBeforeLoading()
    {
        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new() { LmShardGpu = 1 }));
        Assert.Throws<ArgumentException>(() => LiveMusicCommand.Parameters(new() { TextEncoderGpu = 0 }));
        Assert.Equal("off", LiveMusicCommand.Parameters(new() { Prefetch = "off" }).Memory!.Prefetch);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.LiveMusic, Prompt = "x" }.Estimate());
    }

    [Fact]
    public void PolicyRefusalReachesDispatchBeforeAcquisitionOrOpeningTheStream()
    {
        FakeStream stream = new() { Refuse = true };
        IInferenceEngine engine = FakeEngine.Create(stream);
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic };
        ParamState parameters = LiveMusicCommand.Parameters(new() { RamLimit = "1GiB" });
        Assert.Throws<NotSupportedException>(() => GenerationDispatch.Validate(engine, spec, "", parameters));
        Assert.Equal("1GiB", stream.Validated!.Memory!.RamLimit);
        Assert.Null(stream.Request);
    }

    [Fact]
    public async Task TheRender_AppliesTheScheduleAtItsFrames_AndIsAWavOfTheAskedLength()
    {
        FakeStream stream = new();
        IInferenceEngine engine = FakeEngine.Create(stream);
        ParamState parameters = LiveMusicCommand.Parameters(new LiveMusicCommand.Settings
        {
            Style = "disco funk", Seconds = 1, Then = ["0.5:a jazz piano trio", "0.1:ambient", "5:too late"], Seed = 9,
            MultiGpu = "off", Retention = "keep",
        });
        ModelSpec spec = new() { Requested = "magenta-rt3", Modality = Modality.LiveMusic, LocalPath = "x" };

        GenerationDispatch.Validate(engine, spec, "disco funk", parameters);
        GeneratedArtifact artifact = await GenerationDispatch.RunAsync(engine, spec, "disco funk", parameters, null, quiet: true,
            CancellationToken.None);

        Assert.Equal(("disco funk", 9), (stream.Request!.Prompt, stream.Request.Seed));
        Assert.Equal(stream.Validated, stream.Request);
        Assert.Same(parameters.Memory, stream.Request.Memory);
        Assert.Equal("keep", stream.Request.Memory!.Retention);
        // 1 s of 40 ms frames is 25; a change lands before the first frame that starts at or after its time.
        Assert.Equal([(3, "ambient"), (13, "a jazz piano trio")], stream.Styles);
        Assert.Equal(25, stream.FramesGenerated);
        Assert.True(stream.Disposed);
        Assert.Equal("wav", artifact.Extension);
        WavFile.DecodedAudio wav = WavFile.Read(new MemoryStream(artifact.FileBytes!));
        Assert.Equal((Rate, 2, 25 * FrameSamples), (wav.SampleRate, wav.Channels.Length, wav.Channels[0].Length));
        Assert.Equal("25", artifact.Meta["frames"]);
        Assert.Contains("2 style change(s); 1 change(s) after the end were not applied", artifact.Text);
    }

    private sealed class FakeStream : ILiveMusicSession
    {
        public LiveMusicRequest? Request { get; set; }
        public LiveMusicRequest? Validated { get; set; }
        public bool Refuse { get; init; }
        public List<(long Frame, string Prompt)> Styles { get; } = [];
        public bool Disposed { get; private set; }
        public int SampleRate => Rate;
        public int Channels => 2;
        public int FrameSamples => LiveMusicCliTests.FrameSamples;
        public long FramesGenerated { get; private set; }

        public IReadOnlyList<int> SetStyle(string prompt)
        {
            Styles.Add((FramesGenerated, prompt));
            return [1];
        }

        public void SetStyleTokens(IReadOnlyList<int>? tokens) => throw new NotSupportedException();

        public void SetSampling(float temperature, int topK) => throw new NotSupportedException();

        public void Generate(int frames, Span<float> audio)
        {
            audio[..(frames * FrameSamples * Channels)].Fill(0.25f);
            FramesGenerated += frames;
        }

        public void Dispose() => Disposed = true;
    }

    /// <summary>An engine whose live music service opens <see cref="FakeStream"/>.</summary>
    public class FakeEngine : DispatchProxy
    {
        private FakeStream _stream = null!;

        internal static IInferenceEngine Create(object stream)
        {
            IInferenceEngine engine = Create<IInferenceEngine, FakeEngine>();
            ((FakeEngine)(object)engine)._stream = (FakeStream)stream;
            return engine;
        }

        protected override object? Invoke(MethodInfo? method, object?[]? args) => method?.Name switch
        {
            "get_LiveMusic" => new FakeService(_stream),
            "Dispose" => null,
            _ => throw new NotSupportedException($"The fake engine does not serve {method?.Name}."),
        };
    }

    private sealed class FakeService(FakeStream stream) : ILiveMusicService
    {
        public void Validate(ModelSpec spec, LiveMusicRequest request)
        {
            stream.Validated = request;
            if (stream.Refuse) throw new NotSupportedException("Unsupported policy.");
        }

        public Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default)
        {
            stream.Request = request;
            return Task.FromResult<ILiveMusicSession>(stream);
        }
    }
}
