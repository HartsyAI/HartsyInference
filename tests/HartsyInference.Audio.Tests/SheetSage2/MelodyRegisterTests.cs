using HartsyInference.Audio.Models.SheetSage2;
using HartsyInference.Audio.Pipelines;
using Xunit;

namespace HartsyInference.Audio.Tests.SheetSage2;

/// <summary>Single-line register corrections and cases where the raw prediction must win.</summary>
public sealed class MelodyRegisterTests
{
    private const int Rate = SheetSage2Pipeline.SampleRate;

    /// <summary>Use the same decoded register for two different inputs, and cover an accompanied line.</summary>
    [Theory]
    [InlineData(48, 60, 0.13)]
    [InlineData(60, 60, 0.13)]
    [InlineData(72, 72, 0.13)]
    [InlineData(60, 72, 0.28)]
    public void ChecksEveryPitchWithoutChangingReplay(int actual, int decoded, double harmonic)
    {
        int[] steps = [0, 2, 4, 5, 7, 9, 11, 12, 12, 11, 9, 7, 5, 4, 2, 0];
        List<StitchedScoreEvent> events = [];
        float[] audio = new float[steps.Length * Rate / 2];
        for (int i = 0; i < steps.Length; i++)
        {
            events.Add(Event(i, decoded + steps[i]));
            Tone(audio, i, actual + steps[i], harmonic);
        }
        WindowStitcher stitcher = new(new ScoreTokenizer());
        Assert.Equal(steps.Select(step => actual + step), stitcher.ToTimedEvents(events, audio).Select(e => e.Melody![0].Pitch));
        Assert.Equal(steps.Select(step => decoded + step), stitcher.ToTimedEvents(events).Select(e => e.Melody![0].Pitch));
    }

    /// <summary>A single weak, conflicting or unsuitable note vetoes the change for the whole clip.</summary>
    [Fact]
    public void AbstainsWhenEvidenceIsIncomplete()
    {
        List<StitchedScoreEvent> events = [];
        float[] audio = new float[Rate * 2];
        for (int i = 0; i < 4; i++)
        {
            events.Add(Event(i, 60 + i));
            Tone(audio, i, 48 + i, 0.12);
        }
        Assert.Equal(-12, MelodyRegister.OctaveOffset(events, audio));
        float[] withTail = new float[audio.Length + Rate / 100];
        audio.CopyTo(withTail, 0);
        WindowStitcher stitcher = new(new ScoreTokenizer());
        List<TimedScoreEvent> timed = stitcher.ToTimedEvents([.. events, Event(4, 77, duration: 0.01)], withTail);
        Assert.Equal(48, timed[0].Melody![0].Pitch);
        Assert.Equal(77, timed[^1].Melody![0].Pitch);
        Assert.Equal(0, MelodyRegister.OctaveOffset(events[..3], audio));
        Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio.AsSpan(0, audio.Length - 1)));
        foreach (StitchedScoreEvent invalid in new[]
        {
            Event(3, 63, track: 0), Event(3, 63, duration: 0.1), Event(3, 127),
            Event(3, 63, duration: double.NaN), Event(3, 63, chord: true)
        })
        {
            events[3] = invalid;
            Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio));
        }
        events[3] = Event(3, 63);
        Tone(audio, 3, 51, 0.50);
        Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio));
        Tone(audio, 3, 63, 0.12);
        Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio));
        Tone(audio, 3, 51, 0.12);
        Array.Clear(audio, audio.Length - Rate / 4, Rate / 4);
        Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio));
        Array.Clear(audio);
        Assert.Equal(0, MelodyRegister.OctaveOffset(events, audio));
    }

    private static StitchedScoreEvent Event(int index, int pitch, int track = 1, double duration = 0.5, bool chord = false)
    {
        StitchedNote note = new(new ScoreNote(pitch, track, 3), index * 0.5 + duration);
        return new StitchedScoreEvent
        {
            Source = new ScoreEvent { Subbeat = index * 4, TokensByField = [] },
            Seconds = index * 0.5,
            GlobalSubbeat = index * 4,
            Melody = chord ? [note, note] : [note]
        };
    }

    private static void Tone(float[] audio, int index, int pitch, double harmonic)
    {
        double omega = 2 * Math.PI * 440 / Rate * Math.Pow(2, (pitch - 69) / 12.0);
        for (int i = 0; i < Rate / 2; i++)
        {
            double phase = i * omega;
            audio[index * Rate / 2 + i] = (float)(0.5 * (Math.Sin(phase) + harmonic * Math.Sin(2 * phase)
                + 0.15 * Math.Sin(3 * phase)));
        }
    }
}
