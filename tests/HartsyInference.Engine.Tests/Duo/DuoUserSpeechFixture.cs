using System.Globalization;
using HartsyInference.Audio.Io;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The saved user-speech clip and what Whisper-base heard in it: a 16 kHz mono recording of one spoken sentence
/// made with an operating-system voice, and the word times of a whole-clip decode of it.</summary>
internal static class DuoUserSpeechFixture
{
    private const int SampleRate = 16_000;

    private static string FixturePath(string name) =>
        Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", name);

    /// <summary>The clip's samples.</summary>
    internal static float[] Clip()
    {
        WavFile.DecodedAudio wav = WavFile.Read(FixturePath("user_speech_16k.wav"));
        Assert.Equal(SampleRate, wav.SampleRate);
        return wav.ToMono();
    }

    /// <summary>Whisper-base's words for the bare clip, as seconds from its first sample.</summary>
    internal static (string Word, double Start, double End)[] ClipWords()
    {
        List<(string, double, double)> words = [];
        foreach (string line in File.ReadAllLines(FixturePath("user_speech_16k.words.txt")))
        {
            string[] parts = line.Split('\t');
            if (parts.Length == 3)
            {
                words.Add((parts[0], double.Parse(parts[1], CultureInfo.InvariantCulture), double.Parse(parts[2], CultureInfo.InvariantCulture)));
            }
        }
        return [.. words];
    }

    /// <summary>The clip between <paramref name="leadSeconds"/> and <paramref name="tailSeconds"/> of digital silence.</summary>
    internal static float[] Stream(double leadSeconds, double tailSeconds)
    {
        float[] clip = Clip();
        int lead = (int)(leadSeconds * SampleRate);
        float[] stream = new float[lead + clip.Length + (int)(tailSeconds * SampleRate)];
        clip.CopyTo(stream, lead);
        return stream;
    }

    /// <summary>Samples in chunk <paramref name="index"/> on the 17-frames-at-24-fps clock, rounded down: 11,333 or 11,334.</summary>
    internal static int ChunkLength(int index) =>
        (int)((index + 1L) * 17 * SampleRate / 24) - (int)(index * 17L * SampleRate / 24);

    /// <summary>Lower-case letters and digits only.</summary>
    internal static string Letters(string text) => new(text.Where(char.IsLetterOrDigit).Select(char.ToLowerInvariant).ToArray());
}
