using System.Globalization;
using System.Text;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The user-speech steps between the recogniser and the Intent: crop, token alignment, chunk assignment, the gate and the per-chunk
/// text.</summary>
/// <remarks>Transcribed from inclusionAI/Duo at 068e357: <c>duo/preprocessing/pipeline.py::speech_crop</c>, <c>duo/preprocessing/alignment.py</c>
/// (<c>aligned_tokens</c>, <c>token_chunks</c>, <c>speech_gate</c>) and the body texts of <c>duo/preprocessing/video.py</c>. Character positions
/// are UTF-16 indices; Python's <c>isalnum</c> is matched by letters and the three number categories, and lower-casing is per character
/// (a character whose Python <c>lower()</c> grows, such as U+0130, would align differently).</remarks>
public static class DuoUserSpeech
{
    private const int Frames = DuoIntentText.FramesPerChunk;
    private const int Fps = DuoIntentText.Fps;

    /// <summary>The speech span of a recording of <paramref name="durationSeconds"/>, or null when the transcript is empty.</summary>
    /// <exception cref="InvalidDataException">An item has a bad time, or the speech lies past the recording.</exception>
    public static DuoSpeechCrop? Crop(string text, IReadOnlyList<DuoAlignedItem> items, double durationSeconds)
    {
        ArgumentNullException.ThrowIfNull(items);
        if (string.IsNullOrWhiteSpace(text) || items.Count == 0) return null;
        foreach (DuoAlignedItem item in items)
        {
            if (!double.IsFinite(item.StartMs) || !double.IsFinite(item.EndMs) || item.StartMs < 0 || item.EndMs < item.StartMs)
                throw new InvalidDataException("Speech recognition returned an invalid timestamp.");
        }
        int start = (int)Math.Floor(items.Min(i => i.StartMs) * Fps / 1000);
        int last = (int)Math.Ceiling(durationSeconds * Fps);
        int stop = Math.Max(start + 1, Math.Min(last, (int)Math.Ceiling(items.Max(i => i.EndMs) * Fps / 1000)));
        if (start >= last) throw new InvalidDataException("Recognized speech is outside the video timeline.");
        return new DuoSpeechCrop(start, stop, (stop - start + Frames - 1) / Frames);
    }

    /// <summary>The transcript's tokens with times: a token takes the times of the aligned items whose text overlaps it, else the end of the
    /// item before it (or the start of the item after it), all shifted to the cropped clip.</summary>
    /// <exception cref="InvalidDataException">An item's text cannot be found, in order, in the transcript.</exception>
    public static DuoUserToken[] AlignedTokens(DuoIntentTokens tokens, string text, IReadOnlyList<DuoAlignedItem> items, double cropStartSeconds)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(items);
        List<(string Char, int Index, int Width)> normalized = Normalize(text);
        string haystack = string.Concat(normalized.Select(n => n.Char));
        // The haystack position of each normalized character, so a match index maps back to the transcript.
        int[] startOf = new int[normalized.Count + 1];
        for (int i = 0; i < normalized.Count; i++) startOf[i + 1] = startOf[i] + normalized[i].Char.Length;
        List<(int Start, int End, double StartMs, double EndMs)> spans = [];
        int cursor = 0;
        foreach (DuoAlignedItem item in items)
        {
            string needle = string.Concat(Normalize(item.Text).Select(n => n.Char));
            if (needle.Length == 0) continue;
            int found = haystack.IndexOf(needle, startOf[cursor], StringComparison.Ordinal);
            int first = found < 0 ? -1 : Array.IndexOf(startOf, found);
            int after = first < 0 ? -1 : Array.IndexOf(startOf, found + needle.Length, first);
            if (first < 0 || after < 0) throw new InvalidDataException("Forced alignment did not cover recognized text: " + item.Text);
            (string _, int lastIndex, int lastWidth) = normalized[after - 1];
            spans.Add((normalized[first].Index, lastIndex + lastWidth, item.StartMs, item.EndMs));
            cursor = after;
        }
        (int[] ids, (int Start, int End)[] offsets) = tokens.EncodeWithOffsets(text);
        DuoUserToken[] result = new DuoUserToken[ids.Length];
        double crop = cropStartSeconds * 1000;
        for (int t = 0; t < ids.Length; t++)
        {
            (int lo, int hi) = offsets[t];
            (int Start, int End, double StartMs, double EndMs)[] overlaps = [.. spans.Where(s => s.Start < hi && s.End > lo)];
            long start, end;
            if (overlaps.Length > 0)
            {
                start = overlaps.Min(s => Truncate(s.StartMs));
                end = overlaps.Max(s => Truncate(s.EndMs));
            }
            else
            {
                (int Start, int End, double StartMs, double EndMs)[] previous = [.. spans.Where(s => s.End <= lo)];
                (int Start, int End, double StartMs, double EndMs)[] following = [.. spans.Where(s => s.Start >= hi)];
                start = previous.Length > 0 ? previous.Max(s => Truncate(s.EndMs))
                    : following.Length > 0 ? following.Min(s => Truncate(s.StartMs))
                    : 0;
                end = start + 1;
            }
            result[t] = new DuoUserToken(ids[t], start - crop, Math.Max(start + 1, end) - crop, Math.Max(start, end - 1) - crop);
        }
        return result;
    }

    /// <summary>Each chunk's token ids, by commit time against the rounded chunk boundaries.</summary>
    /// <exception cref="InvalidDataException">A token commits outside the <paramref name="count"/> chunks.</exception>
    public static int[][] TokenChunks(IReadOnlyList<DuoUserToken> tokens, int count)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        List<int>[] chunks = [.. Enumerable.Range(0, count).Select(_ => new List<int>())];
        foreach (DuoUserToken token in tokens)
        {
            int index = -1;
            for (int k = 0; k < count && index < 0; k++)
            {
                if (Boundary(k) <= token.CommitMs && token.CommitMs < Boundary(k + 1)) index = k;
            }
            if (index < 0) throw new InvalidDataException("An aligned speech token is outside the cropped video timeline.");
            chunks[index].Add(token.TokenId);
        }
        return [.. chunks.Select(c => c.ToArray())];
    }

    /// <summary>The gate for a request of <paramref name="count"/> chunks starting at global chunk <paramref name="startGlobal"/>.</summary>
    /// <exception cref="InvalidDataException">The first utterance lies outside the request's chunks.</exception>
    public static DuoSpeechGate Gate(IReadOnlyList<DuoUserToken> tokens, int count, int startGlobal = 0)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count), "User speech gate requires a nonempty timeline.");
        DuoUserToken[] ordered = [.. tokens.OrderBy(t => t.StartMs).ThenBy(t => t.EndMs).ThenBy(t => t.CommitMs)];
        if (ordered.Length == 0) return new DuoSpeechGate(null, null, null, null, null);
        double first = ordered[0].StartMs, end = ordered[0].EndMs, commit = ordered[0].CommitMs;
        foreach (DuoUserToken token in ordered.Skip(1))
        {
            if (token.StartMs - end > DuoSpeechGate.UtteranceSilenceMs) break;
            end = Math.Max(end, token.EndMs);
            commit = Math.Max(commit, token.CommitMs);
        }
        int firstBlock = (int)Math.Floor(first * Fps / (Frames * 1000));
        int endBlock = (int)Math.Floor(commit * Fps / (Frames * 1000));
        if (!(0 <= firstBlock && firstBlock <= endBlock && endBlock < count))
            throw new InvalidDataException("The first user utterance is outside the video timeline.");
        return new DuoSpeechGate(first, end, startGlobal + firstBlock, startGlobal + endBlock, startGlobal + endBlock + 1);
    }

    /// <summary>Each chunk's user text: its tokens decoded, or <c>&lt;blank&gt;</c> for a chunk without any.</summary>
    public static string[] BodyTexts(DuoIntentTokens tokens, IReadOnlyList<int[]> chunks) =>
        [.. chunks.Select(ids => ids.Length > 0 ? tokens.Decode(ids) : DuoIntentText.Blank)];

    private static double Boundary(int k) => Math.Round(k * Frames * 1000 / (double)Fps, MidpointRounding.ToEven);

    private static long Truncate(double value) => (long)Math.Truncate(value);

    /// <summary>Upstream's <c>normalized_positions</c>: each alphanumeric character lower-cased, with its index and UTF-16 width.</summary>
    private static List<(string Char, int Index, int Width)> Normalize(string text)
    {
        List<(string, int, int)> result = [];
        int index = 0;
        foreach (Rune rune in text.EnumerateRunes())
        {
            UnicodeCategory category = Rune.GetUnicodeCategory(rune);
            bool alnum = Rune.IsLetter(rune)
                || category is UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber;
            if (alnum) result.Add((Rune.ToLowerInvariant(rune).ToString(), index, rune.Utf16SequenceLength));
            index += rune.Utf16SequenceLength;
        }
        return result;
    }
}
