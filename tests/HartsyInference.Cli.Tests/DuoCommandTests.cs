using HartsyInference.Cli.Commands;
using HartsyInference.Engine.Features.DuoConversation;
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
        Assert.Contains("nothing is downloaded, so give the Whisper model's path",
            DuoCommand.Refusal(Settings(speech: "whisper:base"), spoken), StringComparison.Ordinal);
        Assert.Contains("is not empty", DuoCommand.Refusal(Settings(output: _dir), text), StringComparison.Ordinal);
    }

    private DuoCommand.Settings Settings(string? modelPath = "", string? quant = null, string? split = null, string? speech = null,
        string? output = null) => new()
    {
        Script = _dir, ModelPath = modelPath == "" ? _dir : modelPath, IntentQuant = quant, IntentSplit = split, Ffmpeg = "no-such-ffmpeg-here",
        SpeechModel = speech, Output = output,
    };
}
