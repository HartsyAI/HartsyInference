using System.Diagnostics;
using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Word timestamps on the repo's own 28 test clips against what the upstream implementation gives for them (<c>samples.json</c>: <c>words</c> from the
/// boundary head and <c>ctc_words</c> from the word timestamp head alone), word by word: the same words, the same start and end to a hundredth of a second.
/// A word on which the two differ is listed, with the clip, so a drift shows up as a name and not only a count.</summary>
public sealed class CohereAsrWordTimestampTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("HARTSY_COHERE_ASR_DIR")]
    public void Full_Words_MatchUpstream_OnCuda() => Run("HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_DIR");

    /// <summary>The nano's own heads timing the 2B's transcripts: its words are the same, its times are its own, so this reports and asserts nothing about times.</summary>
    [CudaRealWeightsFact("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_DIR")]
    public void Nano_Words_OnCuda() => Run("HARTSY_COHERE_ASR_NANO_DIR", "HARTSY_COHERE_ASR_DIR");

    private void Run(string modelVariable, string samplesVariable)
    {
        bool full = modelVariable == samplesVariable;
        string folder = Environment.GetEnvironmentVariable(modelVariable)!;
        string samplesFolder = Environment.GetEnvironmentVariable(samplesVariable)!;
        using JsonDocument samples = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(samplesFolder, "tests", "samples.json")));
        using CohereAsrModel model = CohereAsrModel.Load(folder);
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));

        int counted = 0;
        double plain = 0, withBoundary = 0, ctcAlone = 0, decodeWithWords = 0;
        int cjkWords = 0, cjkOff = 0, decodedMismatch = 0, words = 0, textMismatch = 0, boundaryMismatch = 0, ctcMismatch = 0, clips = 0, clipsWithError = 0;
        double worst = 0;
        foreach (JsonElement sample in samples.RootElement.GetProperty("samples").EnumerateArray())
        {
            string language = sample.GetProperty("language").GetString()!;
            string name = Path.GetFileName(sample.GetProperty("audio").GetString()!);
            float[] audio = ReadWav16k(Path.Combine(samplesFolder, "tests", "audio", name));
            JsonElement verbatim = sample.GetProperty("outputs").GetProperty("verbatim");
            // The transcript decides the words; the full model must produce the repo's transcript, the nano's may differ, so the nano aligns the repo's text.
            string text = verbatim.GetProperty("transcript").GetString()!;
            // Times of the same clip three ways, to say what the timestamps cost: the plain decode, and the heads alone on the known text (the word timestamp
            // head with and without the boundary head). Every call here runs the encoder once; the first clip warms the kernels and is not counted.
            Stopwatch clock = Stopwatch.StartNew();
            _ = model.Transcribe(backend, audio, language);
            double plainSeconds = clock.Elapsed.TotalSeconds;
            clock.Restart();
            CohereAsrTranscript refined = model.TranscribeWithWords(backend, audio, language, text: text);
            double refinedSeconds = clock.Elapsed.TotalSeconds;
            clock.Restart();
            CohereAsrTranscript ctcOnly = model.TranscribeWithWords(backend, audio, language, text: text, refineWithBoundaryHead: false);
            double ctcSeconds = clock.Elapsed.TotalSeconds;
            if (counted++ > 0)
            {
                plain += plainSeconds;
                withBoundary += refinedSeconds;
                ctcAlone += ctcSeconds;
            }
            if (full)
            {
                // The whole path, decoding included: the same text and the same words as aligning the repo's transcript.
                clock.Restart();
                CohereAsrTranscript decoded = model.TranscribeWithWords(backend, audio, language);
                if (counted > 1)
                {
                    decodeWithWords += clock.Elapsed.TotalSeconds;
                }
                if (decoded.Text != text || decoded.Words.Count != refined.Words.Count)
                {
                    decodedMismatch++;
                    output.WriteLine($"{name}: decoded '{decoded.Text}' ({decoded.Words.Count} words) vs '{text}' ({refined.Words.Count})");
                }
            }
            clips++;
            clipsWithError += refined.AlignmentError is null ? 0 : 1;

            (string, double, double)[] boundaryExpected = Read(verbatim.GetProperty("words"));
            (string, double, double)[] ctcExpected = Read(verbatim.GetProperty("ctc_words"));
            words += boundaryExpected.Length;
            bool noSpace = language is "ja" or "zh";
            if (noSpace && (refined.Words.Count != boundaryExpected.Length || ctcOnly.Words.Count != ctcExpected.Length))
            {
                // samples.json leaves out the characters the decoder tokenizer has no piece for (see CohereAsrAlignmentTokenizerTests); the words it does hold are
                // compared where they sit among ours, and their times are reported but not asserted, since the extra labels shift their neighbours' frames.
                CompareSubsequence(name, refined.Words, boundaryExpected, ref cjkWords, ref cjkOff);
                continue;
            }
            if (refined.Words.Count != boundaryExpected.Length || ctcOnly.Words.Count != ctcExpected.Length)
            {
                output.WriteLine($"{name}: {refined.Words.Count} words (boundary) / {ctcOnly.Words.Count} (ctc), upstream {boundaryExpected.Length} / {ctcExpected.Length}");
                textMismatch += Math.Abs(refined.Words.Count - boundaryExpected.Length);
                continue;
            }
            for (int i = 0; i < boundaryExpected.Length; i++)
            {
                if (refined.Words[i].Text != boundaryExpected[i].Item1)
                {
                    textMismatch++;
                    output.WriteLine($"{name} word {i}: text '{refined.Words[i].Text}' vs '{boundaryExpected[i].Item1}'");
                }
                double d = Math.Max(Math.Abs(refined.Words[i].Start - boundaryExpected[i].Item2), Math.Abs(refined.Words[i].End - boundaryExpected[i].Item3));
                worst = Math.Max(worst, d);
                if (d > 0.0051)
                {
                    boundaryMismatch++;
                    output.WriteLine($"{name} boundary word {i} '{boundaryExpected[i].Item1}': ours ({refined.Words[i].Start:0.00}, {refined.Words[i].End:0.00}) upstream ({boundaryExpected[i].Item2:0.00}, {boundaryExpected[i].Item3:0.00})");
                }
                double c = Math.Max(Math.Abs(ctcOnly.Words[i].Start - ctcExpected[i].Item2), Math.Abs(ctcOnly.Words[i].End - ctcExpected[i].Item3));
                if (c > 0.0051)
                {
                    ctcMismatch++;
                    output.WriteLine($"{name} ctc word {i} '{ctcExpected[i].Item1}': ours ({ctcOnly.Words[i].Start:0.00}, {ctcOnly.Words[i].End:0.00}) upstream ({ctcExpected[i].Item2:0.00}, {ctcExpected[i].Item3:0.00})");
                }
            }
        }
        output.WriteLine($"timing over {counted - 1} clips (the first is a warm-up): plain decode {plain:0.0} s; decode and words (word timestamp and boundary heads) {decodeWithWords:0.0} s; "
            + $"heads alone on known text: {withBoundary:0.0} s with the boundary head, {ctcAlone:0.0} s without");
        output.WriteLine($"{clips} clips, {words} words: {textMismatch} text mismatches, {boundaryMismatch} boundary-head times off by a frame or more (worst {worst:0.00} s), {ctcMismatch} CTC-only times off, {clipsWithError} clips with an alignment error; {cjkWords} Japanese/Chinese words with extra out-of-vocabulary characters compared by position, {cjkOff} of them off by a frame or more ({(full ? "2B" : "nano")}).");
        if (full)
        {
            Assert.Equal(0, decodedMismatch);
            Assert.Equal(0, textMismatch);
            Assert.Equal(0, boundaryMismatch);
            Assert.Equal(0, ctcMismatch);
        }
    }

    private void CompareSubsequence(string name, IReadOnlyList<CohereAsrWord> ours, (string, double, double)[] expected, ref int compared, ref int off)
    {
        int next = 0;
        foreach (CohereAsrWord word in ours)
        {
            if (next < expected.Length && expected[next].Item1 == word.Text)
            {
                compared++;
                if (Math.Max(Math.Abs(word.Start - expected[next].Item2), Math.Abs(word.End - expected[next].Item3)) > 0.0051)
                {
                    off++;
                }
                next++;
            }
        }
        if (next != expected.Length)
        {
            output.WriteLine($"{name}: only {next} of {expected.Length} upstream words appear in order among ours");
        }
    }

    private static (string, double, double)[] Read(JsonElement list) =>
        [.. list.EnumerateArray().Select(static w => (w[0].GetString()!, w[1].GetDouble(), w[2].GetDouble()))];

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
}
