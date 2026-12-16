using System.Diagnostics;
using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>A clip longer than one 35-second window through the chunk planner, the 2B on the GPU, against the official transformers code on the same clip
/// (<c>tests/python-reference/cohere-asr/official_ref.py</c> over a folder holding the clip and a <c>samples.json</c>): the text it gives for the whole clip, and
/// every word with its start and end, in particular the words either side of each chunk border. The clip is a minute of continuous read speech (LibriSpeech,
/// CC BY 4.0, as distil-whisper/librispeech_long concatenates it); no transcript is held for it, so this compares the two implementations with each other and
/// not with the speaker.
///
/// <para><c>HARTSY_COHERE_ASR_DIR</c> is the 2B folder, <c>HARTSY_COHERE_ASR_LONG_AUDIO</c> the 16 kHz wav and <c>HARTSY_COHERE_ASR_LONG_REF</c> the
/// <c>official.json</c> the reference wrote for it.</para></summary>
public sealed class CohereAsrLongClipTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("HARTSY_COHERE_ASR_DIR", "HARTSY_COHERE_ASR_LONG_AUDIO", "HARTSY_COHERE_ASR_LONG_REF")]
    public void Full_LongClip_MatchesUpstream_OnCuda()
    {
        float[] audio = ReadWav16k(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_LONG_AUDIO")!);
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllBytes(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_LONG_REF")!));
        JsonElement expected = reference.RootElement[0].GetProperty("verbatim");
        string expectedText = expected.GetProperty("transcript").GetString()!;
        (string Text, double Start, double End)[] expectedWords =
            [.. expected.GetProperty("words").EnumerateArray().Select(static w => (w[0].GetString()!, w[1].GetDouble(), w[2].GetDouble()))];
        string language = reference.RootElement[0].GetProperty("language").GetString()!;

        IReadOnlyList<(int Start, int End)> chunks = EnergyChunkPlanner.Plan(audio, 35 * 16_000, 5 * 16_000, 1_600);
        Assert.True(chunks.Count >= 2, "the clip must be longer than one window");
        double[] borders = [.. chunks.Take(chunks.Count - 1).Select(static c => c.End / 16_000.0)];
        output.WriteLine($"{audio.Length / 16_000.0:0.0} s of audio, {chunks.Count} chunks, borders at {string.Join(", ", borders.Select(b => b.ToString("0.00")))} s");

        using CohereAsrModel model = CohereAsrModel.Load(Environment.GetEnvironmentVariable("HARTSY_COHERE_ASR_DIR")!);
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        _ = model.Transcribe(backend, audio[..(8 * 16_000)], language);      // warms the kernels and loads the weights
        Stopwatch clock = Stopwatch.StartNew();
        CohereAsrTranscript ours = model.TranscribeWithWords(backend, audio, language);
        double seconds = clock.Elapsed.TotalSeconds;
        output.WriteLine($"decoded and timed in {seconds:0.0} s ({audio.Length / 16_000.0 / seconds:0.0}x real time); alignment error: {ours.AlignmentError ?? "none"}; unaligned words: {ours.Unaligned.Count}");

        Assert.Equal(expectedText, ours.Text);
        Assert.Equal(expectedWords.Length, ours.Words.Count);
        int textMismatches = 0, off = 0, offNearBorder = 0, nearBorder = 0;
        double worst = 0, worstNearBorder = 0;
        for (int i = 0; i < expectedWords.Length; i++)
        {
            if (ours.Words[i].Text != expectedWords[i].Text)
            {
                textMismatches++;
                output.WriteLine($"word {i}: '{ours.Words[i].Text}' vs '{expectedWords[i].Text}'");
            }
            double d = Math.Max(Math.Abs(ours.Words[i].Start - expectedWords[i].Start), Math.Abs(ours.Words[i].End - expectedWords[i].End));
            bool border = borders.Any(b => Math.Abs(expectedWords[i].Start - b) <= 2.0 || Math.Abs(expectedWords[i].End - b) <= 2.0);
            worst = Math.Max(worst, d);
            if (border)
            {
                nearBorder++;
                worstNearBorder = Math.Max(worstNearBorder, d);
            }
            if (d > 0.0051)
            {
                off++;
                offNearBorder += border ? 1 : 0;
                output.WriteLine($"word {i} '{expectedWords[i].Text}'{(border ? " (near a border)" : "")}: ours ({ours.Words[i].Start:0.00}, {ours.Words[i].End:0.00}) upstream ({expectedWords[i].Start:0.00}, {expectedWords[i].End:0.00})");
            }
        }

        output.WriteLine($"{expectedWords.Length} words: {textMismatches} text mismatches, {off} times off by more than 5 ms (worst {worst:0.000} s); within 2 s of a border: {nearBorder} words, {offNearBorder} off (worst {worstNearBorder:0.000} s)");
        Assert.Equal(0, textMismatches);
        Assert.Equal(0, off);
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
}
