using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>The Qwen3-ASR audio tower, recogniser and forced aligner against the upstream PyTorch modules
/// (<c>tools/qwen3asr/qwen3_asr_reference.py</c>, QwenLM/Qwen3-ASR at 7c6daf7, CPU F32) on tiny random checkpoints.</summary>
public sealed unsafe class Qwen3AsrReferenceTests(ITestOutputHelper output)
{
    private const float Tolerance = 2e-5f;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Asr");

    [Theory]
    [InlineData(37)]
    [InlineData(100)]
    [InlineData(250)]
    [InlineData(300)]
    [InlineData(437)]
    [InlineData(1737)]
    public void AudioTower_MatchesUpstream_FullAndWindowed(int frames)
    {
        using Loaded asr = Loaded.Open("asr");
        using CpuBackend backend = new();
        Tensor mel = asr.Expected[$"mel_{frames}"];
        Assert.Equal(asr.Thinker.Config.Audio.AudioTokens(frames), (int)asr.Expected[$"enc_full_{frames}"].Shape[0]);
        (Qwen3AsrAttentionSpan, string)[] spans = [(Qwen3AsrAttentionSpan.Full, "full"), (Qwen3AsrAttentionSpan.Windowed, "windowed")];
        foreach ((Qwen3AsrAttentionSpan span, string key) in spans)
        {
            using Tensor rows = asr.Thinker.EncodeAudio(backend, mel, frames, span);
            float error = RelativeError(Read(rows), Read(asr.Expected[$"enc_{key}_{frames}"]));
            output.WriteLine($"{frames} frames, {key}: relative error {error:E3}");
            Assert.True(error < Tolerance, $"{frames} frames {key}: relative error {error:E3}");
        }
    }

    [Fact]
    public void Recognizer_PromptLogits_GreedyTokens_AndTeacherForcedLogits_MatchUpstream()
    {
        using Loaded asr = Loaded.Open("asr");
        using CpuBackend backend = new();
        Tensor mel = asr.Expected["mel_250"];
        using Tensor rows = asr.Thinker.EncodeAudio(backend, mel, 250, Qwen3AsrAttentionSpan.Full);
        int[] prompt = Ints(asr.Expected["asr_prompt"]);
        float prefill = RelativeError(asr.Thinker.Logits(backend, prompt, rows), Read(asr.Expected["asr_prompt_logits"]));
        int[] expected = Ints(asr.Expected["asr_greedy"]);
        int[] greedy = asr.Thinker.Greedy(backend, prompt, rows, [], expected.Length, out bool hitLimit);
        int[] full = [.. prompt, .. expected];
        float forced = RelativeError(asr.Thinker.Logits(backend, full, rows), Read(asr.Expected["asr_full_logits"]));
        output.WriteLine($"prompt logits {prefill:E3}, teacher-forced logits {forced:E3}, greedy [{string.Join(", ", greedy)}]");
        Assert.True(prefill < Tolerance, $"prompt logits: relative error {prefill:E3}");
        Assert.True(forced < Tolerance, $"teacher-forced logits: relative error {forced:E3}");
        Assert.Equal(expected, greedy);
        Assert.True(hitLimit);
    }

    [Fact]
    public void Greedy_StopsAtAStopToken_WithoutReturningIt()
    {
        using Loaded asr = Loaded.Open("asr");
        using CpuBackend backend = new();
        using Tensor rows = asr.Thinker.EncodeAudio(backend, asr.Expected["mel_250"], 250, Qwen3AsrAttentionSpan.Full);
        int[] expected = Ints(asr.Expected["asr_greedy"]);
        int[] greedy = asr.Thinker.Greedy(backend, Ints(asr.Expected["asr_prompt"]), rows, [expected[0]], 8, out bool hitLimit);
        Assert.Empty(greedy);
        Assert.False(hitLimit);
    }

    [Fact]
    public void Aligner_Logits_AndTimestampClasses_MatchUpstream()
    {
        using Loaded aligner = Loaded.Open("aligner");
        using CpuBackend backend = new();
        Assert.True(aligner.Thinker.Config.IsForcedAligner);
        Assert.Equal(30, aligner.Thinker.Config.Text.VocabSize);
        using Tensor rows = aligner.Thinker.EncodeAudio(backend, aligner.Expected["aligner_mel"], 437, Qwen3AsrAttentionSpan.Full);
        int[] ids = Ints(aligner.Expected["aligner_ids"]);
        float[] logits = aligner.Thinker.Logits(backend, ids, rows);
        float error = RelativeError(logits, Read(aligner.Expected["aligner_logits"]));
        output.WriteLine($"aligner logits relative error {error:E3}");
        Assert.True(error < Tolerance, $"aligner logits: relative error {error:E3}");
        int classes = aligner.Thinker.Config.Text.VocabSize;
        List<int> picked = [];
        for (int t = 0; t < ids.Length; t++)
        {
            if (ids[t] == aligner.Thinker.Config.TimestampTokenId) picked.Add(Qwen3AsrThinker.ArgMax(logits.AsSpan(t * classes, classes)));
        }
        Assert.Equal(Ints(aligner.Expected["aligner_classes"]), picked);
        Assert.Throws<InvalidOperationException>(() => aligner.Thinker.Greedy(backend, ids, rows, [], 1, out _));
    }

    [Fact]
    public void LogMel_AtTheClipsOwnLength_MatchesTheWhisperFeatureExtractor()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "tiny_expected.safetensors"));
        Dictionary<string, Tensor> expected = loader.GetAllTensors();
        float[] audio = Read(expected["mel_audio"]);
        MelSpectrogramExtractor extractor = new(MelSpectrogramExtractor.WhisperConfig(128));
        using Tensor mel = Qwen3AsrRecognizer.LogMel(extractor, 128, audio, out int frames);
        Assert.Equal(audio.Length / 160, frames);
        float[] reference = Read(expected["mel_expected"]);
        double maxDiff = 0d;
        float[] actual = Read(mel);
        for (int i = 0; i < reference.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - reference[i]));
        output.WriteLine($"log-mel [128, {frames}] max abs difference {maxDiff:E3}");
        // Measured 7.3e-5 on log-mel values of order 1 (FFT and log rounding against numpy).
        Assert.True(maxDiff < 2e-4,$"log-mel max abs difference {maxDiff:E3}");
    }

    [Fact]
    public void LoadWeights_RefusesAMisShapedHead()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "asr_tiny.safetensors"));
        Dictionary<string, Tensor> weights = loader.GetAllTensors();
        Qwen3AsrConfig config = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, "asr_config.json")));
        using Qwen3AsrThinker thinker = new(config with { Text = config.Text with { VocabSize = config.Text.VocabSize + 1 } });
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => thinker.LoadWeights(weights));
        Assert.Contains("lm_head", error.Message);
    }

    internal static float RelativeError(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxDiff = 0d;
        double maxRef = 0d;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"non-finite value at {i}");
            maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
        }
        return (float)(maxDiff / Math.Max(maxRef, 1e-12));
    }

    internal static float[] Read(Tensor t) => new ReadOnlySpan<float>((float*)t.DataPointer, (int)t.ElementCount).ToArray();

    internal static int[] Ints(Tensor t) => new ReadOnlySpan<int>((int*)t.DataPointer, (int)t.ElementCount).ToArray();

    /// <summary>A tiny checkpoint, its thinker and the expected tensors, disposed together.</summary>
    internal sealed class Loaded : IDisposable
    {
        private readonly SafeTensorsLoader _weights;
        private readonly SafeTensorsLoader _expected;

        private Loaded(SafeTensorsLoader weights, SafeTensorsLoader expected, Qwen3AsrThinker thinker)
        {
            _weights = weights;
            _expected = expected;
            Thinker = thinker;
            Expected = expected.GetAllTensors();
        }

        public Qwen3AsrThinker Thinker { get; }

        public Dictionary<string, Tensor> Expected { get; }

        public static Loaded Open(string name)
        {
            SafeTensorsLoader weights = new();
            weights.Load(Path.Combine(Dir, $"{name}_tiny.safetensors"));
            SafeTensorsLoader expected = new();
            expected.Load(Path.Combine(Dir, "tiny_expected.safetensors"));
            Qwen3AsrThinker thinker = new(Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(Dir, $"{name}_config.json"))));
            thinker.LoadWeights(weights.GetAllTensors());
            return new Loaded(weights, expected, thinker);
        }

        public void Dispose()
        {
            Thinker.Dispose();
            _weights.Dispose();
            _expected.Dispose();
        }
    }
}
