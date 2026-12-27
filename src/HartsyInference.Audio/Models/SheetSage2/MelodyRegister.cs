using HartsyInference.Audio.Dsp.Telephony;
using HartsyInference.Audio.Pipelines;

namespace HartsyInference.Audio.Models.SheetSage2;

/// <summary>Checks for a consistent octave error in a single instrumental line. The released decoder can
/// return identical notes for recordings an octave apart, even before ABC conversion.</summary>
internal static class MelodyRegister
{
    private const int Rate = SheetSage2Pipeline.SampleRate;
    private const int Block = Rate * 80 / 1000;

    /// <summary>Lower the entire line only when every note independently supports that register.</summary>
    internal static int OctaveOffset(IReadOnlyList<StitchedScoreEvent> events, ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
        {
            return 0;
        }
        Dictionary<int, GoertzelBank> banks = [];
        HashSet<int> pitchClasses = [];
        double lastEnd = 0;
        foreach (StitchedScoreEvent item in events)
        {
            if (item.Melody is not { Count: > 0 } notes)
            {
                continue;
            }
            StitchedNote note = notes[0];
            int pitch = note.Note.Pitch;
            if (notes.Count != 1 || note.Note.Track != 1 || pitch is < 12 or > 126
                || !(item.Seconds >= lastEnd && note.EndSeconds <= (double)audio.Length / Rate
                    && note.EndSeconds > item.Seconds))
            {
                return 0;
            }
            lastEnd = note.EndSeconds;
            // The decoder may start another note a few milliseconds before the clip ends.
            // A tail truncated below the stitcher's minimum is neither evidence nor a correction target.
            if (note.EndSeconds - item.Seconds < WindowStitcher.MinimumNoteSeconds && note.EndSeconds == (double)audio.Length / Rate)
            {
                continue;
            }
            if (note.EndSeconds - item.Seconds < 3.0 * Block / Rate)
            {
                return 0;
            }
            if (!banks.TryGetValue(pitch, out GoertzelBank? bank))
            {
                double hz = 440 * Math.Pow(2, (pitch - 69) / 12.0);
                bank = new GoertzelBank(Rate, [hz / 2, hz]);
                banks.Add(pitch, bank);
            }
            // Sample twice inside the note to avoid attacks, boundaries and brief bass transients.
            double third = (note.EndSeconds - item.Seconds) / 3;
            if (!LowerDominates(bank, audio, item.Seconds + third) || !LowerDominates(bank, audio, note.EndSeconds - third))
            {
                return 0;
            }
            pitchClasses.Add(pitch % 12);
        }
        // A repeated tone over a pedal bass is insufficient evidence.
        return pitchClasses.Count >= 4 ? -12 : 0;
    }

    private static bool LowerDominates(GoertzelBank bank, ReadOnlySpan<float> audio, double center)
    {
        ReadOnlySpan<float> samples = audio.Slice((int)Math.Round(center * Rate) - Block / 2, Block);
        double energy = 0;
        foreach (float sample in samples)
        {
            energy += sample * sample;
        }
        if (energy < Block * 1e-8)
        {
            return false;
        }
        Span<float> power = stackalloc float[2];
        bank.Compute(samples, power);
        // A sinusoid accounts for 2 * power / Block of the block energy. Require a dominant
        // fundamental and little energy at the predicted pitch, even with accompaniment.
        double scale = Block * energy / 2;
        return power[0] >= 0.75 * scale && power[1] <= 0.10 * scale;
    }
}
