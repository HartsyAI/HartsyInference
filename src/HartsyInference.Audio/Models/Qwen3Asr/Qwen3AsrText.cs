using System.Globalization;
using System.Text;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>The text and signal helpers around the Qwen3-ASR models, transcribed from QwenLM/Qwen3-ASR at 7c6daf7:
/// <c>qwen_asr/inference/utils.py</c> (repetition repair, output parsing, long-audio splitting, range normalisation) and
/// <c>qwen_asr/inference/qwen3_forced_aligner.py</c> (word splitting for the aligner and timestamp repair).</summary>
/// <remarks>Strings are handled per Unicode code point, as Python does. Japanese and Korean word splitting need upstream's
/// nagisa and soynlp tokenisers and are refused.</remarks>
public static class Qwen3AsrText
{
    /// <summary>The marker between the language line and the transcript in the recogniser's output.</summary>
    public const string AsrTextTag = "<asr_text>";

    /// <summary>Upstream <c>MIN_ASR_INPUT_SECONDS</c>: split chunks shorter than this are zero-padded up to it.</summary>
    public const double MinInputSeconds = 0.5;

    private const string LanguagePrefix = "language ";

    // Python str.splitlines() boundaries.
    private static readonly string[] LineBreaks =
        ["\r\n", "\n", "\r", "\v", "\f", "\u001c", "\u001d", "\u001e", "\u0085", char.ConvertFromUtf32(0x2028), char.ConvertFromUtf32(0x2029)];

    /// <summary>Upstream <c>detect_and_fix_repetitions</c>: a character repeated more than <paramref name="threshold"/> times
    /// collapses to one, then the first pattern of up to 20 characters repeated at least <paramref name="threshold"/> times
    /// collapses to one copy, recursively on the rest.</summary>
    public static string FixRepetitions(string text, int threshold = 20)
    {
        ArgumentNullException.ThrowIfNull(text);
        int[] runes = Runes(text);
        List<int> collapsed = new(runes.Length);
        for (int i = 0; i < runes.Length;)
        {
            int count = 1;
            while (i + count < runes.Length && runes[i + count] == runes[i]) count++;
            if (count > threshold) collapsed.Add(runes[i]);
            else for (int k = 0; k < count; k++) collapsed.Add(runes[i + k]);
            i += count;
        }
        List<int> output = new(collapsed.Count);
        FixPatterns([.. collapsed], threshold, 20, output);
        return Join(output);
    }

    /// <summary>Upstream <c>parse_asr_output</c>: the repaired output split into the language (canonical name, empty when
    /// unknown or silent) and the transcript. With <paramref name="forcedLanguage"/> the whole output is the transcript.</summary>
    public static (string Language, string Text) ParseOutput(string? raw, string? forcedLanguage = null)
    {
        string s = (raw ?? string.Empty).Trim();
        if (s.Length == 0) return (string.Empty, string.Empty);
        s = FixRepetitions(s);
        if (!string.IsNullOrEmpty(forcedLanguage)) return (forcedLanguage, s);
        int tag = s.IndexOf(AsrTextTag, StringComparison.Ordinal);
        if (tag < 0) return (string.Empty, s.Trim());
        string meta = s[..tag];
        string text = s[(tag + AsrTextTag.Length)..];
        if (meta.Contains("language none", StringComparison.OrdinalIgnoreCase))
        {
            return (string.Empty, text.Trim());
        }
        foreach (string rawLine in meta.Split(LineBreaks, StringSplitOptions.None))
        {
            string line = rawLine.Trim();
            if (line.Length == 0) continue;
            if (line.StartsWith(LanguagePrefix, StringComparison.OrdinalIgnoreCase))
            {
                string value = line[LanguagePrefix.Length..].Trim();
                return (value.Length > 0 ? NormalizeLanguageName(value) : string.Empty, text.Trim());
            }
        }
        return (string.Empty, text.Trim());
    }

    /// <summary>Upstream <c>normalize_language_name</c>: first letter upper case, the rest lower case.</summary>
    public static string NormalizeLanguageName(string language)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(language);
        string s = language.Trim();
        return s[..1].ToUpperInvariant() + s[1..].ToLowerInvariant();
    }

    /// <summary>The units the forced aligner times, upstream <c>encode_timestamp</c> for every language but Japanese and Korean
    /// (<c>tokenize_space_lang</c>): whitespace-separated words keeping only letters, numbers and apostrophes, with each CJK
    /// ideograph its own unit.</summary>
    /// <exception cref="NotSupportedException"><paramref name="language"/> is Japanese or Korean.</exception>
    public static IReadOnlyList<string> SplitWords(string text, string? language = null)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!CanSplitWords(language))
        {
            throw new NotSupportedException($"Forced alignment of {language} needs upstream's word tokeniser, which is not ported.");
        }
        List<string> words = [];
        StringBuilder current = new();
        foreach (string segment in SplitWhitespace(text))
        {
            current.Clear();
            foreach (Rune rune in segment.EnumerateRunes())
            {
                if (IsKept(rune)) current.Append(rune.ToString());
            }
            if (current.Length == 0) continue;
            StringBuilder buffer = new();
            foreach (Rune rune in current.ToString().EnumerateRunes())
            {
                if (IsCjk(rune.Value))
                {
                    if (buffer.Length > 0) words.Add(buffer.ToString());
                    buffer.Clear();
                    words.Add(rune.ToString());
                }
                else
                {
                    buffer.Append(rune.ToString());
                }
            }
            if (buffer.Length > 0) words.Add(buffer.ToString());
        }
        return words;
    }

    /// <summary>False for the languages <see cref="SplitWords"/> refuses: Japanese and Korean, which upstream splits with nagisa
    /// and soynlp.</summary>
    public static bool CanSplitWords(string? language) =>
        language is null || !(language.Equals("japanese", StringComparison.OrdinalIgnoreCase)
            || language.Equals("korean", StringComparison.OrdinalIgnoreCase));

    /// <summary>Upstream <c>fix_timestamp</c>: values outside the longest non-decreasing run are replaced, one or two in a row
    /// by the nearer kept neighbour, longer runs by linear interpolation between the kept values around them; results are
    /// truncated to integers.</summary>
    public static int[] FixTimestamps(ReadOnlySpan<double> data)
    {
        int n = data.Length;
        if (n == 0) return [];
        int[] dp = new int[n];
        int[] parent = new int[n];
        Array.Fill(dp, 1);
        Array.Fill(parent, -1);
        for (int i = 1; i < n; i++)
        {
            for (int j = 0; j < i; j++)
            {
                if (data[j] <= data[i] && dp[j] + 1 > dp[i])
                {
                    dp[i] = dp[j] + 1;
                    parent[i] = j;
                }
            }
        }
        int maxIdx = 0;
        for (int i = 1; i < n; i++)
        {
            if (dp[i] > dp[maxIdx]) maxIdx = i;
        }
        bool[] normal = new bool[n];
        for (int idx = maxIdx; idx != -1; idx = parent[idx]) normal[idx] = true;
        double[] result = data.ToArray();
        int pos = 0;
        while (pos < n)
        {
            if (normal[pos])
            {
                pos++;
                continue;
            }
            int end = pos;
            while (end < n && !normal[end]) end++;
            double? left = null;
            for (int k = pos - 1; k >= 0; k--)
            {
                if (normal[k])
                {
                    left = result[k];
                    break;
                }
            }
            double? right = null;
            for (int k = end; k < n; k++)
            {
                if (normal[k])
                {
                    right = result[k];
                    break;
                }
            }
            int anomalies = end - pos;
            for (int k = pos; k < end; k++)
            {
                if (anomalies <= 2)
                {
                    result[k] = left is null ? right!.Value
                        : right is null ? left.Value
                        : k - (pos - 1) <= end - k ? left.Value : right.Value;
                }
                else if (left is not null && right is not null)
                {
                    double step = (right.Value - left.Value) / (anomalies + 1);
                    result[k] = left.Value + step * (k - pos + 1);
                }
                else
                {
                    result[k] = (left ?? right)!.Value;
                }
            }
            pos = end;
        }
        int[] fixedValues = new int[n];
        for (int i = 0; i < n; i++) fixedValues[i] = (int)Math.Truncate(result[i]);
        return fixedValues;
    }

    /// <summary>Upstream <c>split_audio_into_chunks</c>: cuts audio longer than <paramref name="maxChunkSeconds"/> at the quietest
    /// <paramref name="minWindowMs"/> window within <paramref name="searchExpandSeconds"/> of each nominal cut; the chunks tile
    /// the audio exactly, and a chunk shorter than <see cref="MinInputSeconds"/> is zero-padded at its end.</summary>
    /// <remarks>Window energies are summed in double precision where upstream's <c>np.convolve</c> sums float32, so a cut between
    /// two windows of near-equal energy can land differently.</remarks>
    public static IReadOnlyList<(float[] Samples, double OffsetSeconds)> SplitAudio(ReadOnlySpan<float> wav, int sampleRate,
        double maxChunkSeconds, double searchExpandSeconds = 5.0, double minWindowMs = 100.0)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(sampleRate, 1);
        if (!(maxChunkSeconds > 0)) throw new ArgumentOutOfRangeException(nameof(maxChunkSeconds));
        int total = wav.Length;
        if (total / (double)sampleRate <= maxChunkSeconds) return [(wav.ToArray(), 0d)];
        int maxLen = (int)(maxChunkSeconds * sampleRate);
        int expand = (int)(searchExpandSeconds * sampleRate);
        int win = Math.Max(4, (int)(minWindowMs / 1000.0 * sampleRate));
        List<(float[], double)> chunks = [];
        int start = 0;
        double offset = 0d;
        while (total - start > maxLen)
        {
            int cut = start + maxLen;
            int left = Math.Max(start, cut - expand);
            int right = Math.Min(total, cut + expand);
            int boundary;
            if (right - left <= win)
            {
                boundary = cut;
            }
            else
            {
                ReadOnlySpan<float> seg = wav[left..right];
                double[] prefix = new double[seg.Length + 1];
                for (int i = 0; i < seg.Length; i++) prefix[i + 1] = prefix[i] + Math.Abs(seg[i]);
                int minPos = 0;
                double minSum = double.MaxValue;
                for (int p = 0; p + win <= seg.Length; p++)
                {
                    double sum = prefix[p + win] - prefix[p];
                    if (sum < minSum)
                    {
                        minSum = sum;
                        minPos = p;
                    }
                }
                int inner = 0;
                for (int k = 1; k < win; k++)
                {
                    if (Math.Abs(seg[minPos + k]) < Math.Abs(seg[minPos + inner])) inner = k;
                }
                boundary = left + minPos + inner;
            }
            boundary = Math.Min(Math.Max(boundary, start + 1), total);
            chunks.Add((wav[start..boundary].ToArray(), offset));
            offset += (boundary - start) / (double)sampleRate;
            start = boundary;
        }
        chunks.Add((wav[start..total].ToArray(), offset));
        int minLen = (int)(MinInputSeconds * sampleRate);
        for (int i = 0; i < chunks.Count; i++)
        {
            (float[] samples, double off) = chunks[i];
            if (samples.Length < minLen)
            {
                float[] padded = new float[minLen];
                samples.CopyTo(padded, 0);
                chunks[i] = (padded, off);
            }
        }
        return chunks;
    }

    /// <summary>Upstream <c>float_range_normalize</c>: audio whose peak exceeds 1 is divided by the peak, then clipped to [-1, 1].</summary>
    public static float[] NormalizeRange(ReadOnlySpan<float> audio)
    {
        float[] output = audio.ToArray();
        float peak = 0f;
        foreach (float v in output) peak = Math.Max(peak, Math.Abs(v));
        if (peak == 0f) return output;
        for (int i = 0; i < output.Length; i++)
        {
            float v = peak > 1f ? output[i] / peak : output[i];
            output[i] = Math.Clamp(v, -1f, 1f);
        }
        return output;
    }

    private static void FixPatterns(int[] s, int threshold, int maxLen, List<int> output)
    {
        int n = s.Length;
        int minRepeat = threshold * 2;
        if (n < minRepeat)
        {
            output.AddRange(s);
            return;
        }
        int i = 0;
        while (i <= n - minRepeat)
        {
            for (int k = 1; k <= maxLen; k++)
            {
                if (i + k * threshold > n) break;
                bool valid = true;
                for (int rep = 1; rep < threshold && valid; rep++) valid = SameSlice(s, i, i + rep * k, k);
                if (!valid) continue;
                int end = i + threshold * k;
                while (end + k <= n && SameSlice(s, i, end, k)) end += k;
                for (int c = 0; c < k; c++) output.Add(s[i + c]);
                FixPatterns(s[end..], threshold, maxLen, output);
                return;
            }
            output.Add(s[i]);
            i++;
        }
        for (int c = i; c < n; c++) output.Add(s[c]);
    }

    /// <summary>Python's <c>s[b:b+k] == s[a:a+k]</c>: a slice running past the end is shorter, so unequal.</summary>
    private static bool SameSlice(int[] s, int a, int b, int k)
    {
        if (b + k > s.Length) return false;
        for (int c = 0; c < k; c++)
        {
            if (s[a + c] != s[b + c]) return false;
        }
        return true;
    }

    private static bool IsKept(Rune rune)
    {
        if (rune.Value == '\'') return true;
        UnicodeCategory category = Rune.GetUnicodeCategory(rune);
        return category is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
            or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter or UnicodeCategory.DecimalDigitNumber
            or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber;
    }

    private static bool IsCjk(int code) =>
        code is >= 0x4E00 and <= 0x9FFF or >= 0x3400 and <= 0x4DBF or >= 0x20000 and <= 0x2A6DF or >= 0x2A700 and <= 0x2B73F
            or >= 0x2B740 and <= 0x2B81F or >= 0x2B820 and <= 0x2CEAF or >= 0xF900 and <= 0xFAFF;

    private static IEnumerable<string> SplitWhitespace(string text)
    {
        StringBuilder current = new();
        foreach (Rune rune in text.EnumerateRunes())
        {
            if (Rune.IsWhiteSpace(rune) || rune.Value is >= 0x1C and <= 0x1F)
            {
                if (current.Length > 0) yield return current.ToString();
                current.Clear();
            }
            else
            {
                current.Append(rune.ToString());
            }
        }
        if (current.Length > 0) yield return current.ToString();
    }

    private static int[] Runes(string text)
    {
        List<int> runes = new(text.Length);
        foreach (Rune rune in text.EnumerateRunes()) runes.Add(rune.Value);
        return [.. runes];
    }

    private static string Join(List<int> runes)
    {
        StringBuilder sb = new(runes.Count);
        foreach (int r in runes) sb.Append(new Rune(r).ToString());
        return sb.ToString();
    }
}
