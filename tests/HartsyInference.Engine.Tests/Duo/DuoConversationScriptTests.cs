using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Features.DuoConversation;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The offline route's script folder: text and WAV turns in order, the assistant's files resolved inside the folder, and the malformed cases
/// refused by name before anything loads.</summary>
public sealed class DuoConversationScriptTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"duo-script-{Guid.NewGuid():N}");

    public DuoConversationScriptTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void ReadsTextAndSpeechTurnsInOrder()
    {
        File.WriteAllBytes(Path.Combine(_dir, "p.png"), [1]);
        // One second of 8 kHz stereo; the script reads it as 16 kHz mono.
        float[] left = new float[8000], right = new float[8000];
        left[100] = 0.5f;
        File.WriteAllBytes(Path.Combine(_dir, "q.wav"), AudioClipCodec.EncodeWav(left, right, 8000));
        Write("""
            { "description": "A guide.", "portrait": "p.png",
              "turns": [ { "at": 0, "text": "hello there", "seconds": 1.5 }, { "at": 3.25, "wav": "q.wav" } ] }
            """);

        DuoConversationScript script = DuoConversationScript.Read(_dir);

        Assert.Equal("A guide.", script.Description);
        Assert.Equal(Path.Combine(_dir, "p.png"), script.PortraitPath);
        Assert.Null(script.UserImagePath);
        Assert.True(script.HasSpeech);
        Assert.Equal("hello there", script.Turns[0].Text);
        Assert.Equal(1.5, script.Turns[0].Seconds);
        Assert.Equal(3.25, script.Turns[1].StartSeconds);
        Assert.InRange(script.Turns[1].Speech!.Length, 15_990, 16_010);
    }

    [Theory]
    [InlineData("""{ "turns": [] }""", "names no turns")]
    [InlineData("""{ "turns": [ { "at": 0 } ] }""", "one of text and wav")]
    [InlineData("""{ "turns": [ { "at": 0, "text": "a", "wav": "q.wav" } ] }""", "one of text and wav")]
    [InlineData("""{ "turns": [ { "at": 2, "text": "a" }, { "at": 1, "text": "b" } ] }""", "before the turn ahead")]
    [InlineData("""{ "portrait": "../p.png", "turns": [ { "at": 0, "text": "a" } ] }""", "outside the folder")]
    [InlineData("""{ "turns": [ { "at": 0, "wav": "missing.wav" } ] }""", "does not exist")]
    [InlineData("""{ "turns": [ { "at": -1, "text": "a" } ] }""", "0 s or later")]
    [InlineData("""{ "turns": [ { "text": "a" } ] }""", "has no \"at\"")]
    [InlineData("""{ "turns": [ { "at": 0, "text": "a", "speed": 2 } ] }""", "is not a conversation script")]
    [InlineData("""{ "voice": "v.wav", "turns": [ { "at": 0, "text": "a" } ] }""", "is not a conversation script")]
    public void RefusesAMalformedScriptByName(string json, string reason)
    {
        Write(json);
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => DuoConversationScript.Read(_dir));
        Assert.Contains(reason, error.Message, StringComparison.Ordinal);
    }

    private void Write(string json) => File.WriteAllText(Path.Combine(_dir, DuoConversationScript.FileName), json);
}
