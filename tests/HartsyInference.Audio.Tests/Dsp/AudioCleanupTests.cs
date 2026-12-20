using HartsyInference.Audio.Dsp.Cleanup;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The cleanup on a synthetic song whose clean version is known: notes that decay over noise that follows them, and a waveform that
/// repeats with a decoder's frames and gets louder with the music.</summary>
public sealed class AudioCleanupTests
{
    private const double Seconds = 24;

    [Theory]
    [InlineData(48000, 1920.0, 2, -8.0)]
    // The estimate is never louder than the audio shows it to be. One channel gives that comparison half as many values, so it cuts more.
    [InlineData(48000, 1920.0, 1, -7.0)]
    [InlineData(44100, 1764.0, 2, -8.0)]
    [InlineData(44100, 1837.5, 2, -8.0)]
    public void Buzz_TakesOutThePattern_AndLeavesTheMusic(int rate, double period, int channels, double leftDb)
    {
        float[][] music = Music(rate, channels, Seconds), pattern = Pattern(music, rate, period);
        float[][] song = Sum(music, pattern);
        AudioCleanupResult result = AudioCleanup.Apply(song, rate, Settings(AudioCleanupLevel.Buzz, period));
        Assert.True(result.PatternRemoved);
        Assert.True(result.PatternShare > 0.9, $"pattern found in {result.PatternShare:P0} of the bands");

        double before = Power(pattern), left = Power(Difference(result.Channels, music));
        Assert.True(10 * Math.Log10(left / before) < leftDb, $"{10 * Math.Log10(left / before):0.0} dB of the pattern is left");
        Assert.True(10 * Math.Log10(left / Power(music)) < -35, $"the music moved by {10 * Math.Log10(left / Power(music)):0.0} dB");
    }

    [Fact]
    public void Buzz_RemovesPatternBesideBandsWithoutIt()
    {
        const int rate = 48000;
        float[][] music = Music(rate, 2, Seconds);
        float[][] pattern = Pattern(music, rate, 1920, gapFromHz: 6000, gapToHz: 8000);
        AudioCleanupResult result = AudioCleanup.Apply(Sum(music, pattern), rate, Settings(AudioCleanupLevel.Buzz, 1920));
        Assert.True(result.PatternRemoved);
        double left = 10 * Math.Log10(Power(Difference(result.Channels, music)) / Power(pattern));
        Assert.True(left < -8.0, $"{left:0.0} dB of the pattern is left");
    }

    [Fact]
    public void Buzz_LowersThePatternMeasure_AtItsPeriodOnly()
    {
        float[][] music = Music(48000, 1, Seconds);
        float[][] song = Sum(music, Pattern(music, 48000, 1920));
        float[] cleaned = AudioCleanup.Apply(song, 48000, Settings(AudioCleanupLevel.Buzz, 1920)).Channels[0];
        Assert.True(FramePattern.Level(cleaned, 1920) < FramePattern.Level(song[0], 1920) - 6);
        Assert.InRange(FramePattern.Level(cleaned, 1931) - FramePattern.Level(song[0], 1931), -1.5, 1.5);
    }

    [Theory]
    [InlineData(1920.0)]
    [InlineData(1837.5)]
    public void Buzz_GivesMusicWithoutAPatternBack_AsItWas(double period)
    {
        float[][] music = Music(48000, 2, Seconds);
        AudioCleanupResult result = AudioCleanup.Apply(music, 48000, Settings(AudioCleanupLevel.Buzz, period));
        Assert.False(result.PatternRemoved);
        Assert.Same(music, result.Channels);
    }

    [Fact]
    public void Buzz_AtAPeriodTheAudioDoesNotHave_ChangesNothing()
    {
        float[][] music = Music(48000, 1, Seconds);
        float[][] song = Sum(music, Pattern(music, 48000, 1920));
        Assert.Same(song, AudioCleanup.Apply(song, 48000, Settings(AudioCleanupLevel.Buzz, 1931)).Channels);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Buzz_KeepsSounds_ThatRepeatWithTheFrames(int channels)
    {
        const int rate = 48000;
        // A drum sample on sixteenths at 125 BPM, which is every third frame, and tones held on overtones of the frame rate.
        float[] hit = Hit(0.12), drums = new float[(int)(rate * Seconds)];
        for (int at = 0; at < drums.Length; at += 3 * 1920)
            for (int i = 0; i < hit.Length && at + i < drums.Length; i++) drums[at + i] += hit[i];
        Assert.InRange(Taken(channels, drums), -0.05, 0.05);
        Assert.InRange(Taken(channels, Tones(Seconds, 1, 2200, 2201)), -0.05, 0.05);
        // Shorter notes differ from each other; a frame must not learn them from its neighbours.
        Assert.InRange(Taken(channels, Tones(1.5, 12, 500, 3750)), -0.015, 0.015);

        float[] Tones(double noteSeconds, int together, int lowest, int highest)
        {
            Random random = new(4);
            float[] notes = new float[(int)(rate * Seconds)];
            int length = (int)(noteSeconds * rate);
            for (int at = 0; at + length <= notes.Length; at += length)
                for (int tone = 0; tone < together; tone++)
                {
                    double pitch = 25 * random.Next(lowest / 25, highest / 25 + 1), phase = 2 * Math.PI * random.NextDouble();
                    for (int i = 0; i < length; i++)
                    {
                        double level = 0.005 * Math.Min(1, Math.Min(i, length - i) / 480.0);
                        notes[at + i] += (float)(level * Math.Sin(2 * Math.PI * pitch * i / rate + phase));
                    }
                }
            return notes;
        }
    }

    [Fact]
    public void Buzz_PutsNothingIntoSilence_BeforeAnAttack()
    {
        const int rate = 48000, silent = rate / 2;
        float[][] music = Music(rate, 2, Seconds), song = Sum(music, Pattern(music, rate, 1920));
        List<int> attacks = [];
        for (int at = 2 * rate + 700; at + rate < song[0].Length; at += 3 * rate + 311) attacks.Add(at);
        foreach (int at in attacks)
            foreach (float[] channel in song) Array.Clear(channel, at - silent, silent);
        AudioCleanupResult result = AudioCleanup.Apply(song, rate, Settings(AudioCleanupLevel.Buzz, 1920));
        Assert.True(result.PatternRemoved);
        double loudest = attacks.Max(at => Power([.. result.Channels.Select(channel => channel[(at - 1920)..(at - 48)])]));
        double attack = attacks.Average(at => Power([.. result.Channels.Select(channel => channel[at..(at + 1920)])]));
        double before = 10 * Math.Log10(loudest / attack + 1e-30);
        Assert.True(before < -54, $"the silence before an attack holds {before:0.0} dB of it");
    }

    [Fact]
    public void Buzz_ChangesDrumsAlone_ByLittle()
    {
        float[] hit = Hit(0.12), bar = new float[48000 * 24];
        for (int at = 0; at < bar.Length; at += 3 * 1920)
            for (int i = 0; i < hit.Length && at + i < bar.Length; i++) bar[at + i] += hit[i];
        // The end of each hit reaches into the frames between the hits and repeats there too, so the test for a pattern passes.
        float[] cleaned = AudioCleanup.Apply([bar], 48000, Settings(AudioCleanupLevel.Buzz, 1920)).Channels[0];
        double moved = 10 * Math.Log10(Power(Difference([bar], [cleaned])) / Power([bar]) + 1e-30);
        Assert.True(moved < -20, $"the drums moved by {moved:0.0} dB");
    }

    [Theory]
    [InlineData(AudioCleanupLevel.Buzz, float.NaN)]
    [InlineData(AudioCleanupLevel.Strong, float.PositiveInfinity)]
    public void AudioThatIsNotFinite_IsLeftAsItIs(AudioCleanupLevel level, float bad)
    {
        float[][] song = Music(48000, 2, 5);
        song[1][100_000] = bad;
        Assert.Same(song, AudioCleanup.Apply(song, 48000, Settings(level, 1920)).Channels);
    }

    [Fact]
    public void Off_ReturnsTheSameArrays_Untouched()
    {
        float[][] music = Music(48000, 2, 5);
        float[][] song = Sum(music, Pattern(music, 48000, 1920)), copy = [.. song.Select(channel => channel.ToArray())];
        AudioCleanupResult result = AudioCleanup.Apply(song, 48000, Settings(AudioCleanupLevel.Off, 1920));
        Assert.Same(song, result.Channels);
        Assert.Equal(copy[0], song[0]);
        Assert.Equal(copy[1], song[1]);
    }

    [Theory]
    [InlineData(AudioCleanupLevel.Buzz)]
    [InlineData(AudioCleanupLevel.Light)]
    [InlineData(AudioCleanupLevel.Strong)]
    public void NoLevel_WritesToItsInput(AudioCleanupLevel level)
    {
        float[][] music = Music(48000, 2, 6);
        float[][] song = Sum(music, Pattern(music, 48000, 1920)), copy = [.. song.Select(channel => channel.ToArray())];
        AudioCleanup.Apply(song, 48000, Settings(level, 1920));
        Assert.Equal(copy[0], song[0]);
        Assert.Equal(copy[1], song[1]);
    }

    [Theory]
    [InlineData(AudioCleanupLevel.Buzz)]
    [InlineData(AudioCleanupLevel.Light)]
    [InlineData(AudioCleanupLevel.Strong)]
    public void Silence_StaysSilence(AudioCleanupLevel level)
    {
        float[][] silence = [new float[48000 * 6], new float[48000 * 6]];
        AudioCleanupResult result = AudioCleanup.Apply(silence, 48000, Settings(level, 1920));
        Assert.False(result.PatternRemoved);
        Assert.All(result.Channels, channel => Assert.All(channel, value => Assert.Equal(0f, value)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(700)]
    [InlineData(5000)]
    [InlineData(48000)]
    public void VeryShortAudio_KeepsItsLength_AndStaysFinite(int samples)
    {
        float[][] shortAudio = [.. Music(48000, 2, 2).Select(channel => channel[..samples])];
        Assert.Same(shortAudio, AudioCleanup.Apply(shortAudio, 48000, Settings(AudioCleanupLevel.Buzz, 1920)).Channels);
        float[][] strong = AudioCleanup.Apply(shortAudio, 48000, Settings(AudioCleanupLevel.Strong, 1920)).Channels;
        Assert.All(strong, channel => Assert.Equal(samples, channel.Length));
        Assert.All(strong, channel => Assert.All(channel, value => Assert.True(float.IsFinite(value))));
    }

    [Fact]
    public void Hiss_IsLoweredInPauses_NotUnderTheMusic()
    {
        const int rate = 48000;
        Random random = new(11);
        float[] song = new float[rate * 12];
        for (int i = 0; i < song.Length; i++)
        {
            // Two seconds of broad, loud sound, then two seconds with nothing but hiss.
            double loud = i / (2 * rate) % 2 == 0 ? 0.2 : 0;
            song[i] = (float)((loud + 0.0005) * (2 * random.NextDouble() - 1));
        }
        float[] light = Reduced(AudioCleanupLevel.Light), strong = Reduced(AudioCleanupLevel.Strong);
        // The measure is flat over frequency, so what lies under the fade above 1 to 2 kHz keeps it from the full 6 and 10 dB.
        Assert.InRange(Change(light, 2.5, 3.5), -6.0, -4.5);
        Assert.InRange(Change(strong, 2.5, 3.5), -10.0, -7.0);
        Assert.InRange(Change(strong, 4.5, 5.5), -0.05, 0.05);

        float[] Reduced(AudioCleanupLevel level) =>
            AudioCleanup.Apply([song], rate, new AudioCleanupSettings { Level = level }).Channels[0];

        double Change(float[] cleaned, double from, double to)
        {
            Range part = (int)(from * rate)..(int)(to * rate);
            return 10 * Math.Log10(Power([cleaned[part]]) / Power([song[part]]));
        }
    }

    [Theory]
    [InlineData(AudioCleanupLevel.Buzz)]
    [InlineData(AudioCleanupLevel.Strong)]
    public void ACancelledRun_Stops(AudioCleanupLevel level)
    {
        using CancellationTokenSource source = new();
        source.Cancel();
        float[][] song = [new float[48000 * 5]];
        Assert.ThrowsAny<OperationCanceledException>(() => AudioCleanup.Apply(song, 48000, Settings(level, 1920), source.Token));
        Assert.ThrowsAny<OperationCanceledException>(() => PeriodicNoiseRemover.Remove(song, 48000, 1920, source.Token));
        Assert.ThrowsAny<OperationCanceledException>(() => HissReducer.Reduce(song, 48000, HissReduction.Light, source.Token));
    }

    [Fact]
    public void Buzz_WithoutAPeriod_IsRefused()
    {
        float[][] song = [new float[48000 * 5]];
        Assert.Throws<ArgumentException>(() => AudioCleanup.Apply(song, 48000, new AudioCleanupSettings { Level = AudioCleanupLevel.Buzz }));
    }

    [Theory]
    [InlineData(null, AudioCleanupLevel.Off)]
    [InlineData(" ", AudioCleanupLevel.Off)]
    [InlineData("OFF", AudioCleanupLevel.Off)]
    [InlineData("buzz", AudioCleanupLevel.Buzz)]
    [InlineData("Light", AudioCleanupLevel.Light)]
    [InlineData(" strong ", AudioCleanupLevel.Strong)]
    public void Parse_ReadsTheFourWords(string? word, AudioCleanupLevel level) => Assert.Equal(level, AudioCleanupSettings.Parse(word));

    [Theory]
    [InlineData("medium")]
    [InlineData("1")]
    public void Parse_RefusesAnotherWord_AndNamesTheChoices(string word) =>
        Assert.Contains(AudioCleanupSettings.Words, Assert.Throws<ArgumentException>(() => AudioCleanupSettings.Parse(word)).Message);

    /// <summary>How much of <paramref name="part"/> is lost when it plays over a song with the pattern: 0 for nothing, 1 for all of it.</summary>
    private static double Taken(int channels, float[] part)
    {
        float[][] music = Music(48000, channels, Seconds), song = Sum(music, Pattern(music, 48000, 1920));
        float[][] mix = Sum(song, [.. song.Select(_ => part)]);
        float[] alone = Cleaned(song), together = Cleaned(mix);
        double product = 0, size = 0;
        for (int i = 0; i < part.Length; i++)
        {
            product += (part[i] + alone[i] - together[i]) * (double)part[i];
            size += (double)part[i] * part[i];
        }
        return product / size;

        static float[] Cleaned(float[][] audio)
        {
            AudioCleanupResult result = AudioCleanup.Apply(audio, 48000, Settings(AudioCleanupLevel.Buzz, 1920));
            Assert.True(result.PatternRemoved);
            return result.Channels[0];
        }
    }

    /// <summary>A burst of high noise that dies away in 20 ms steps, as a closed hi-hat does.</summary>
    private static float[] Hit(double level)
    {
        Random random = new(5);
        float[] hit = new float[5760];
        double last = 0;
        for (int i = 0; i < hit.Length; i++)
        {
            double noise = 2 * random.NextDouble() - 1;
            hit[i] = (float)(level * (noise - last) * Math.Exp(-i / 960.0));
            last = noise;
        }
        return hit;
    }

    private static AudioCleanupSettings Settings(AudioCleanupLevel level, double period) => new() { Level = level, PeriodSamples = period };

    /// <summary>Plucked notes with eight partials each, none on a multiple of 25 Hz, and broad noise that follows their loudness.</summary>
    private static float[][] Music(int rate, int channels, double seconds)
    {
        Random random = new(3);
        float[][] music = [.. Enumerable.Range(0, channels).Select(_ => new float[(int)(rate * seconds)])];
        double envelope = 0, pitch = 0;
        for (int i = 0; i < music[0].Length; i++)
        {
            if (i % (rate / 3) == 0)
            {
                pitch = 130.8 * Math.Pow(2, random.Next(0, 24) / 12.0) * 1.0031;
                envelope = 0.1 + 0.25 * random.NextDouble();
            }
            envelope *= 1 - 5.0 / rate;
            double time = i / (double)rate, tone = 0;
            for (int partial = 1; partial <= 8; partial++) tone += Math.Sin(2 * Math.PI * pitch * partial * time) / partial;
            for (int channel = 0; channel < channels; channel++)
                music[channel][i] = (float)(envelope * (tone * (channel == 0 ? 1 : 0.8) + 0.1 * (2 * random.NextDouble() - 1)));
        }
        return music;
    }

    /// <summary>A waveform of many harmonics of the frame rate, at about 1 percent of the music's slow loudness.</summary>
    private static float[][] Pattern(float[][] music, int rate, double period, int gapFromHz = 0, int gapToHz = 0)
    {
        Random random = new(9);
        // Up to 20 kHz, the end of the last band that is searched.
        int harmonics = (int)(20000 * period / rate);
        double[] phase = [.. Enumerable.Range(0, harmonics).Select(_ => 2 * Math.PI * random.NextDouble())];
        // One period in fine steps, read at the fraction of the period that each sample falls on.
        const int fine = 1 << 14;
        float[] wave = new float[fine + 1];
        for (int i = 0; i <= fine; i++)
            for (int h = (int)(600 * period / rate); h < harmonics; h++)
                if (h * rate / period < gapFromHz || h * rate / period >= gapToHz)
                    wave[i] += (float)(Math.Sin(2 * Math.PI * h * (i % fine) / fine + phase[h]) / Math.Sqrt(harmonics));
        float[][] pattern = [.. music.Select(channel => new float[channel.Length])];
        double level = 0;
        for (int i = 0; i < music[0].Length; i++)
        {
            level += (Math.Abs(music[0][i]) - level) * 8 / rate;
            double place = i / period % 1 * fine;
            int before = (int)place;
            double value = wave[before] + (wave[before + 1] - wave[before]) * (place - before);
            foreach (float[] channel in pattern) channel[i] = (float)(0.04 * level * value);
        }
        return pattern;
    }

    private static float[][] Sum(float[][] a, float[][] b) => [.. a.Zip(b, (x, y) => x.Zip(y, (p, q) => p + q).ToArray())];

    private static float[][] Difference(float[][] a, float[][] b) => [.. a.Zip(b, (x, y) => x.Zip(y, (p, q) => p - q).ToArray())];

    private static double Power(float[][] signal) => signal.Average(channel => channel.Average(value => (double)value * value));
}
