using System.Text;

namespace HartsyInference.Audio.Notation;

/// <summary>Spells one MIDI pitch for the score writer.
///
/// <para>This is not <c>AbcPitchSpelling.NoteToAbc</c>. The reference writer picks, among a flat, a natural and a sharp
/// spelling, the one that matches the key signature, then the smallest alteration, then the side the key leans to; it never
/// writes a double accidental. The decoder's table spells remote keys with doubles, so the two differ and the reference wins here.</para></summary>
internal static class AbcNoteSpelling
{
    /// <summary>Writes <paramref name="pitch"/> against <paramref name="key"/>, marking an accidental only where the bar has not set it.</summary>
    /// <param name="active">Accidental per letter written so far in this bar; the caller clears it at each barline.</param>
    internal static string Spell(int pitch, string key, Dictionary<int, int> active)
    {
        AbcKeySignatures.TryGetAccidentals(key, out int[] signature);
        int signatureSum = 0;
        foreach (int value in signature) signatureSum += value;
        bool preferSharp = signatureSum >= 0;
        (int Mismatch, int Size, int Lean, char Letter, int Alteration, int Octave)? best = null;
        for (int letter = 0; letter < 7; letter++)
        {
            for (int alteration = -1; alteration <= 1; alteration++)
            {
                int basis = pitch - alteration - 60 - AbcKeySignatures.NaturalPitchClasses[letter];
                if (basis % 12 != 0) continue;
                (int, int, int, char, int, int) candidate = (alteration != signature[letter] ? 1 : 0, Math.Abs(alteration),
                    (preferSharp ? alteration < 0 : alteration > 0) ? 1 : 0, AbcKeySignatures.Letters[letter], alteration, basis / 12);
                if (best is null || candidate.CompareTo(best.Value) < 0) best = candidate;
            }
        }
        (_, _, _, char name, int chosen, int octave) = best!.Value;
        int index = AbcKeySignatures.Letters.IndexOf(name);
        StringBuilder text = new StringBuilder();
        if (chosen != (active.TryGetValue(index, out int current) ? current : signature[index]))
        {
            text.Append(chosen switch { -1 => '_', 0 => '=', _ => '^' });
            active[index] = chosen;
        }
        if (octave < 0) text.Append(name).Append(',', -octave);
        else if (octave == 0) text.Append(name);
        else text.Append(char.ToLowerInvariant(name)).Append('\'', octave - 1);
        return text.ToString();
    }
}
