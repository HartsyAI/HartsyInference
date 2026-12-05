using HartsyInference.Cli.Commands;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Tests that set the process-wide models root run alone.</summary>
[CollectionDefinition("ModelsRootKnob", DisableParallelization = true)]
public sealed class ModelsRootKnobCollection;

/// <summary><c>hartsy duo</c>'s recogniser selection, checked before anything loads: a Whisper id is accepted when its files are under the models root
/// and refused, naming the folder it expected, when they are not (nothing is downloaded); a Whisper folder and a Qwen3-ASR speech folder are
/// accepted; an unknown reference or engine is refused with the message the conversation service gives, since both resolve through
/// <see cref="DuoSpeechSelection"/>.</summary>
[Collection("ModelsRootKnob")]
public sealed class DuoCommandSpeechTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"duo-cli-speech-{Guid.NewGuid():N}");
    private readonly string _portrait;
    private readonly DuoConversationScript _spoken;

    public DuoCommandSpeechTests()
    {
        Directory.CreateDirectory(_dir);
        _portrait = Path.Combine(_dir, "p.png");
        File.WriteAllBytes(_portrait, [1]);
        _spoken = new DuoConversationScript("A guide.", _portrait, null, [DuoUserTurn.FromSpeech(0, new float[16_000])]);
        KnobStore.Set(EngineKnobs.ModelsRoot, _dir);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public void AWhisperId_IsAcceptedWhenItsFilesAreUnderTheModelsRoot_AndRefusedNamingTheFolderWhenNot()
    {
        string missing = Refusal("whisper:base");
        Assert.StartsWith("Whisper model 'whisper:base' is not on disk", missing, StringComparison.Ordinal);
        Assert.Contains("audio/stt/openai--whisper-base under the models root", missing, StringComparison.Ordinal);
        Assert.Contains("Nothing is downloaded", missing, StringComparison.Ordinal);

        Whisper(Path.Combine(_dir, "audio", "stt", "openai--whisper-base"));
        Assert.StartsWith("ffmpeg (", Refusal("whisper:base"), StringComparison.Ordinal);   // past the speech check, stopped by the fake ffmpeg
    }

    [Fact]
    public void AWhisperFolder_AndAQwen3AsrSpeechFolder_AreAccepted()
    {
        Assert.StartsWith("ffmpeg (", Refusal(Whisper(Path.Combine(_dir, "my-whisper"))), StringComparison.Ordinal);

        string speech = Path.Combine(_dir, "speech");
        foreach (string part in (string[])["recognizer", "forced-aligner"])
        {
            Directory.CreateDirectory(Path.Combine(speech, part));
            File.WriteAllText(Path.Combine(speech, part, "config.json"), "{}");
        }
        Assert.StartsWith("ffmpeg (", Refusal(speech, "qwen3-asr"), StringComparison.Ordinal);
        Assert.Contains("set the speech engine to qwen3-asr", Refusal(speech), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("whispr:base", null)]
    [InlineData("whisper:base", "deepspeech")]
    [InlineData("whisper:base", "qwen3-asr")]
    public void AnUnknownReferenceOrEngine_IsRefusedWithTheEnginesMessage(string speech, string? engine)
    {
        string? expected = DuoSpeechSelection.Refusal(engine, speech);
        Assert.NotNull(expected);
        Assert.Equal(expected, Refusal(speech, engine));
    }

    private string Refusal(string speech, string? engine = null) => DuoCommand.Refusal(new DuoCommand.Settings
    {
        Script = _dir, ModelPath = _dir, Ffmpeg = "no-such-ffmpeg-here", SpeechModel = speech, SpeechEngine = engine,
    }, _spoken)!;

    private static string Whisper(string folder)
    {
        Directory.CreateDirectory(folder);
        foreach (string name in (string[])["vocab.json", "merges.txt", "config.json", "model.safetensors"])
        {
            File.WriteAllText(Path.Combine(folder, name), "");
        }
        return folder;
    }
}
