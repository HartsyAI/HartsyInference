using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Transcripts of the model repo's own 28 test clips (two FLEURS clips for each of 14 languages) against two things: the text the upstream
/// transformers implementation gives for the same clip (<c>samples.json</c>, "transcript"), which the engine should reproduce, and the human reference
/// (word error rate; character error rate for Japanese and Chinese, which are not written with spaces). The first measures our port, the second the model.
/// Both transcript modes are run. Each result is a row of the report written to <c>HARTSY_COHERE_ASR_REPORT</c> when that is set.</summary>
public sealed class CohereAsrTranscriptTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("HARTSY_COHERE_ASR_DIR")]
    public void Full_TestClips_OnCuda() => Run("HARTSY_COHERE_ASR_DIR");

    [CudaRealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_DIR")]
    public void Nano_TestClips_OnCuda() => Run("HARTSY_COHERE_ASR_NANO_DIR");

    private void Run(string modelVariable)
    {
        string folder = Environment.GetEnvironmentVariable(modelVariable)!;
        string samplesPath = Path.Combine(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_DIR")!, "tests", "samples.json");
        using JsonDocument samples = JsonDocument.Parse(File.ReadAllBytes(samplesPath));
        using CohereAsrModel model = CohereAsrModel.Load(folder);
        // HARTSY_COHERE_ASR_TF32=1 measures the engine-wide TF32 GEMMs instead of the exact float32 ones the model runs by default.
        model.ExactGemms = Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_TF32") != "1";
        output.WriteLine($"exact float32 GEMMs: {model.ExactGemms}");
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Stopwatch load = Stopwatch.StartNew();
        model.PreloadWeights(backend);
        output.WriteLine($"weights resident in {load.Elapsed.TotalSeconds:0.0} s");

        StringBuilder report = new();
        report.AppendLine("clip\tmode\tlanguage\tseconds\tdecode_ms\tmatches_upstream\terror_vs_reference\tmetric\ttext");
        Dictionary<string, (double Errors, double Words)> byLanguage = [];
        int matches = 0, total = 0;
        double audioSeconds = 0, decodeMs = 0;

        foreach (JsonElement sample in samples.RootElement.GetProperty("samples").EnumerateArray())
        {
            string language = sample.GetProperty("language").GetString()!;
            string name = Path.GetFileName(sample.GetProperty("audio").GetString()!);
            string reference = sample.GetProperty("reference").GetString()!;
            float[] audio = ReadWav16k(Path.Combine(Path.GetDirectoryName(samplesPath)!, "audio", name));
            double seconds = audio.Length / 16000.0;
            foreach (string mode in new[] { "verbatim", "clean" })
            {
                string upstream = sample.GetProperty("outputs").GetProperty(mode).GetProperty("transcript").GetString()!;
                Stopwatch clock = Stopwatch.StartNew();
                string text = model.Transcribe(backend, audio, language, verbatim: mode == "verbatim");
                clock.Stop();
                bool same = text == upstream;
                bool characters = language is "ja" or "zh";
                (int errors, int length) = Distance(Normalize(text, characters), Normalize(reference, characters), characters);
                total++;
                matches += same ? 1 : 0;
                audioSeconds += seconds;
                decodeMs += clock.Elapsed.TotalMilliseconds;
                if (mode == "verbatim")
                {
                    byLanguage[language] = byLanguage.GetValueOrDefault(language) is var (e, w) ? (e + errors, w + length) : (errors, length);
                }
                report.AppendLine(string.Join('\t', name, mode, language, seconds.ToString("0.00", CultureInfo.InvariantCulture),
                    clock.Elapsed.TotalMilliseconds.ToString("0", CultureInfo.InvariantCulture), same ? "yes" : "NO",
                    (length == 0 ? 0 : (double)errors / length).ToString("0.000", CultureInfo.InvariantCulture), characters ? "CER" : "WER", text));
                if (!same)
                {
                    output.WriteLine($"DIFFERS {name} {mode}\n  ours:     {text}\n  upstream: {upstream}");
                }
            }
        }

        double wordErrors = 0, words = 0, charErrors = 0, chars = 0;
        foreach ((string language, (double errors, double length)) in byLanguage)
        {
            bool characters = language is "ja" or "zh";
            output.WriteLine($"{language}: {(characters ? "CER" : "WER")} {errors / length:P1} ({errors}/{length})");
            if (characters) { charErrors += errors; chars += length; } else { wordErrors += errors; words += length; }
        }
        output.WriteLine($"verbatim, all space-separated languages: WER {wordErrors / words:P2} ({wordErrors}/{words}); ja+zh: CER {charErrors / chars:P2} ({charErrors}/{chars})");
        output.WriteLine($"{matches}/{total} transcripts equal upstream's; {audioSeconds:0.0} s of audio decoded in {decodeMs / 1000:0.0} s (real-time factor {decodeMs / 1000 / audioSeconds:0.000})");

        string? path = Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_REPORT");
        if (!string.IsNullOrEmpty(path))
        {
            File.WriteAllText(path, report.ToString());
        }
        Assert.Equal(total, matches);
    }

    /// <summary>Lower-cased text with punctuation and symbols removed, and (for languages written without spaces) every space too.</summary>
    internal static string Normalize(string text, bool dropSpaces)
    {
        StringBuilder result = new();
        foreach (char c in text.Normalize(NormalizationForm.FormKC).ToLowerInvariant())
        {
            UnicodeCategory category = char.GetUnicodeCategory(c);
            bool punctuation = category is >= UnicodeCategory.ConnectorPunctuation and <= UnicodeCategory.OtherPunctuation
                || category is UnicodeCategory.MathSymbol or UnicodeCategory.CurrencySymbol or UnicodeCategory.ModifierSymbol or UnicodeCategory.OtherSymbol;
            if (punctuation || (dropSpaces && char.IsWhiteSpace(c)))
            {
                continue;
            }
            result.Append(char.IsWhiteSpace(c) ? ' ' : c);
        }
        return result.ToString().Trim();
    }

    /// <summary>Edit distance between the hypothesis and the reference over words (or over characters), and the reference's length in those units.</summary>
    internal static (int Errors, int Length) Distance(string hypothesis, string reference, bool characters)
    {
        string[] h = characters ? [.. hypothesis.EnumerateRunes().Select(static r => r.ToString())] : hypothesis.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        string[] r = characters ? [.. reference.EnumerateRunes().Select(static x => x.ToString())] : reference.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        int[] previous = Enumerable.Range(0, r.Length + 1).ToArray();
        for (int i = 1; i <= h.Length; i++)
        {
            int[] current = new int[r.Length + 1];
            current[0] = i;
            for (int j = 1; j <= r.Length; j++)
            {
                current[j] = Math.Min(Math.Min(previous[j] + 1, current[j - 1] + 1), previous[j - 1] + (h[i - 1] == r[j - 1] ? 0 : 1));
            }
            previous = current;
        }
        return (previous[r.Length], r.Length);
    }

    private static float[] ReadWav16k(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int position = 12;
        while (position + 8 <= bytes.Length)
        {
            string id = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BitConverter.ToInt32(bytes, position + 4);
            if (id == "data")
            {
                float[] samples = new float[size / 2];
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = BitConverter.ToInt16(bytes, position + 8 + 2 * i) / 32768f;
                }
                return samples;
            }
            position += 8 + size + (size & 1);
        }
        throw new InvalidDataException($"{path} has no data chunk.");
    }

    [Theory]
    [InlineData("The cat, sat!", "the cat sat", false, 0, 3)]
    [InlineData("a b c", "a x c d", false, 2, 4)]
    [InlineData("日本 語", "日本語です", true, 2, 5)]
    public void ErrorRate_CountsEdits(string hypothesis, string reference, bool characters, int errors, int length)
    {
        (int e, int l) = Distance(Normalize(hypothesis, characters), Normalize(reference, characters), characters);
        Assert.Equal((errors, length), (e, l));
    }
}
