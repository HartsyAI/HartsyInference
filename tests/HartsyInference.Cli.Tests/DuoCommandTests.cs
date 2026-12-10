using HartsyInference.Cli.Commands;
using HartsyInference.Engine.Features.DuoConversation;
using Spectre.Console;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy duo</c> refuses what cannot run before it loads anything: no release folder (nothing is downloaded), no assistant, spoken turns
/// without a recogniser, a quantized Intent without its cache file, a bad layer split, and an ffmpeg that does not run.</summary>
public sealed class DuoCommandTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"duo-cli-{Guid.NewGuid():N}");
    private readonly string _portrait;

    public DuoCommandTests()
    {
        Directory.CreateDirectory(_dir);
        _portrait = Path.Combine(_dir, "p.png");
        File.WriteAllBytes(_portrait, [1]);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void RefusesBeforeLoading()
    {
        DuoConversationScript text = new("A guide.", _portrait, null, [DuoUserTurn.FromText(0, "hi")]);
        DuoConversationScript spoken = text with { Turns = [DuoUserTurn.FromSpeech(0, new float[16_000])] };
        DuoCommand.Settings ok = Settings();

        Assert.Contains("nothing is downloaded", DuoCommand.Refusal(Settings(modelPath: null), text), StringComparison.Ordinal);
        Assert.Contains("needs a description", DuoCommand.Refusal(ok, text with { Description = null }), StringComparison.Ordinal);
        Assert.Contains("needs a portrait", DuoCommand.Refusal(ok, text with { PortraitPath = null }), StringComparison.Ordinal);
        Assert.Contains("--speech-model", DuoCommand.Refusal(ok, spoken), StringComparison.Ordinal);
        Assert.Contains("unknown block type", DuoCommand.Refusal(Settings(quant: "q3_zz"), text), StringComparison.Ordinal);
        Assert.Contains("--intent-quant-cache", DuoCommand.Refusal(Settings(quant: "q6_k"), text), StringComparison.Ordinal);
        Assert.Contains("--intent-split", DuoCommand.Refusal(Settings(split: "30,x"), text), StringComparison.Ordinal);
        Assert.Contains("ffmpeg ('no-such-ffmpeg-here') does not run", DuoCommand.Refusal(ok, text), StringComparison.Ordinal);
        Assert.Contains("--speech-engine needs --speech-model", DuoCommand.Refusal(Settings(speechEngine: "qwen3-asr"), text), StringComparison.Ordinal);
        Assert.Contains("is not empty", DuoCommand.Refusal(Settings(output: _dir), text), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("auto", null, null)]
    [InlineData("cuda", 1, null)]
    [InlineData("cuda:1", null, "cuda:2")]
    [InlineData("cuda:1", null, "cuda:2+cuda:3")]
    [InlineData("cuda", 1, "cuda:0")]
    [InlineData("auto", 1, "cuda:0+cuda:2")]
    [InlineData("vulkan", 1, "vulkan:0,vulkan:2")]
    [InlineData("cpu", null, null)]
    public void AcceptsTheDeviceForms(string backend, int? gpu, string? intentDevices) =>
        Assert.Null(DuoCommand.DeviceRefusal(Settings(backend: backend, gpu: gpu, devices: intentDevices)));

    [Theory]
    [InlineData("tpu", null, null, "-b/--gpu: Unknown backend 'tpu'. Valid: auto, cpu, cuda, vulkan.")]
    [InlineData("cuda:x", null, null, "-b/--gpu: Backend selector 'cuda:x' has an invalid device ordinal 'x'")]
    [InlineData("cpu", 1, null, "-b/--gpu: Backend 'cpu' cannot run on device 1")]
    [InlineData("cuda", -1, null, "--gpu must be a non-negative CUDA ordinal.")]
    [InlineData("cuda:1", 1, null, "already names a device")]
    [InlineData("cuda", 1, "tpu", "--intent-devices: Unknown backend 'tpu'. Valid: auto, cpu, cuda, vulkan.")]
    [InlineData("cuda", 1, "cuda:0+cuda:z", "--intent-devices: Backend selector 'cuda:z' has an invalid device ordinal 'z'")]
    [InlineData("cuda", 1, "cuda:1+cuda:0", "--intent-devices: cuda:1 is the engine's own device")]
    [InlineData("cuda:1", null, "cuda:0,cuda:1", "--intent-devices: cuda:1 is the engine's own device")]
    [InlineData("cuda", 1, "cuda:0+cuda:2,cuda:2", "names a device twice")]
    public void RefusesAnUnknownOrRepeatedDeviceBeforeLoading(string backend, int? gpu, string? intentDevices, string expected)
    {
        string? refusal = DuoCommand.DeviceRefusal(Settings(backend: backend, gpu: gpu, devices: intentDevices));

        Assert.NotNull(refusal);
        Assert.Contains(expected, refusal, StringComparison.Ordinal);
    }

    [Fact]
    public void RefusalReportsTheDeviceProblemThroughTheCommandsOwnRefusal()
    {
        DuoConversationScript script = new("A guide.", _portrait, null, [DuoUserTurn.FromText(0, "hi")]);

        Assert.Contains("Unknown backend 'tpu'", DuoCommand.Refusal(Settings(backend: "tpu"), script), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("cuda:1", new[] { "cuda:1" })]
    [InlineData("cuda:1,cuda:2", new[] { "cuda:1", "cuda:2" })]
    [InlineData("cuda:1+cuda:2", new[] { "cuda:1", "cuda:2" })]
    [InlineData(" cuda:1 + cuda:2 , cuda:3 ", new[] { "cuda:1", "cuda:2", "cuda:3" })]
    [InlineData("cuda:1++cuda:2,,", new[] { "cuda:1", "cuda:2" })]
    [InlineData("", new string[0])]
    public void IntentDevicesSplitOnCommaAndPlus(string list, string[] expected) =>
        Assert.Equal(expected, DuoCommand.Devices(list));

    [Fact]
    public void NoIntentDevicesIsAnEmptyList() => Assert.Empty(DuoCommand.Devices(null));

    [Fact]
    public void GpuAndBackendBindThroughTheParser()
    {
        (int code, DuoCommand.Settings? seen, _) = Parse("duo", Path.Combine(_dir, "no-such-script"), "-b", "cuda", "--gpu", "1",
            "--intent-devices", "cuda:0+cuda:2");

        Assert.Equal(1, code);   // the missing script folder stops the command before anything loads
        Assert.NotNull(seen);
        Assert.Equal("cuda", seen.Backend);
        Assert.Equal(1, seen.Gpu);
        Assert.Equal(["cuda:0", "cuda:2"], DuoCommand.Devices(seen.IntentDevices));
    }

    [Fact]
    public void GpuDefaultsToUnsetAndBackendToAuto()
    {
        (_, DuoCommand.Settings? seen, _) = Parse("duo", Path.Combine(_dir, "no-such-script"), "--backend", "vulkan");

        Assert.NotNull(seen);
        Assert.Null(seen.Gpu);
        Assert.Equal("vulkan", seen.Backend);
    }

    [Fact]
    public void AnUnknownOptionIsStillRefusedByTheParser()
    {
        (int code, DuoCommand.Settings? seen, string output) = Parse("duo", _dir, "--tpu", "1");

        Assert.NotEqual(0, code);
        Assert.Null(seen);
        Assert.Contains("Unknown option", output, StringComparison.Ordinal);
    }

    [Fact]
    public void HelpListsTheBackendAndDeviceOptions()
    {
        (int code, _, string output) = Parse("duo", "--help");

        Assert.Equal(0, code);
        string flat = string.Join(' ', output.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.Contains("--backend", flat, StringComparison.Ordinal);
        Assert.Contains("--gpu", flat, StringComparison.Ordinal);
        Assert.Contains("--intent-devices", flat, StringComparison.Ordinal);
        Assert.Contains("Primary CUDA device ordinal", flat, StringComparison.Ordinal);
        Assert.Contains("',' or '+'", flat, StringComparison.Ordinal);
    }

    /// <summary>Runs the duo command through Spectre's parser with a console that writes to a string, returning the exit code, the settings the
    /// parser bound (null when it refused the arguments) and what was printed.</summary>
    private static (int Code, DuoCommand.Settings? Settings, string Output) Parse(params string[] args)
    {
        using StringWriter writer = new();
        IAnsiConsole console = AnsiConsole.Create(new AnsiConsoleSettings
        {
            Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Out = new AnsiConsoleOutput(writer),
            Interactive = InteractionSupport.No,
        });
        console.Profile.Width = 200;
        SettingsCapture capture = new();
        CommandApp app = new();
        app.Configure(config =>
        {
            config.ConfigureConsole(console);
            config.Settings.StrictParsing = true;   // as Program does: an option no command declares is refused
            config.SetInterceptor(capture);
            config.AddCommand<DuoCommand>("duo");
        });
        int code = app.Run(args);
        return (code, capture.Seen, writer.ToString());
    }

    private sealed class SettingsCapture : ICommandInterceptor
    {
        public DuoCommand.Settings? Seen { get; private set; }

        public void Intercept(CommandContext context, CommandSettings settings) => Seen = settings as DuoCommand.Settings;
    }

    [Fact]
    public void SpeechEngineAndModelBindThroughTheParser_AndHelpListsThem()
    {
        (_, DuoCommand.Settings? seen, _) = Parse("duo", Path.Combine(_dir, "no-such-script"), "--speech-engine", "qwen3-asr", "--speech-model", _dir);
        Assert.NotNull(seen);
        Assert.Equal("qwen3-asr", seen.SpeechEngine);
        Assert.Equal(_dir, seen.SpeechModel);

        (_, _, string help) = Parse("duo", "--help");
        string flat = string.Join(' ', help.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.Contains("--speech-engine", flat, StringComparison.Ordinal);
        Assert.Contains("whisper (default) or qwen3-asr", flat, StringComparison.Ordinal);
    }

    private DuoCommand.Settings Settings(string? modelPath = "", string? quant = null, string? split = null, string? speech = null,
        string? output = null, string backend = "auto", int? gpu = null, string? devices = null, string? speechEngine = null) => new()
    {
        Script = _dir, ModelPath = modelPath == "" ? _dir : modelPath, IntentQuant = quant, IntentSplit = split, Ffmpeg = "no-such-ffmpeg-here",
        SpeechModel = speech, SpeechEngine = speechEngine, Output = output, Backend = backend, Gpu = gpu, IntentDevices = devices,
    };
}
