using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Engine.Audio;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class WhisperLongFormTests
{
    private const int Rate = 16_000;

    [Theory]
    [InlineData("distil-whisper/distil-small.en", 15)]
    [InlineData("DISTIL-WHISPER/DISTIL-SMALL.EN", 15)]
    [InlineData("openai/whisper-small.en", 30)]
    [InlineData("distil-whisper/distil-medium.en", 30)]
    [InlineData("distil-whisper/distil-large-v3.5", 30)]
    public void OnlyLongDistilSmallUsesShorterWindows(string model, int expectedSeconds)
    {
        using SttRunner runner = new((_, _, _) => throw new InvalidOperationException())
        {
            MaxInputSeconds = WhisperPipeline.WindowSeconds,
            LongFormChunkSeconds = SttCatalog.WhisperLongFormChunkSeconds(model),
        };
        float[] audio = new float[Rate * 32];
        Array.Fill(audio, 0.25f);
        Array.Clear(audio, 12 * Rate, Rate / 2);
        Array.Clear(audio, 26 * Rate, Rate / 2);
        Assert.Equal(30 * Rate, Assert.Single(LongFormTranscription.Plan(audio[..(30 * Rate)], Rate, runner)).Length);

        IReadOnlyList<SpeechWindow> windows = LongFormTranscription.Plan(audio, Rate, runner);
        Assert.Equal(expectedSeconds == 15 ? 3 : 2, windows.Count);
        int position = 0;
        foreach (SpeechWindow window in windows)
        {
            Assert.Equal(position, window.Start);
            Assert.False(window.HardCut);
            Assert.InRange(window.Length, Rate, expectedSeconds * Rate);
            position += window.Length;
        }
        Assert.Equal(audio.Length, position);
    }
}
