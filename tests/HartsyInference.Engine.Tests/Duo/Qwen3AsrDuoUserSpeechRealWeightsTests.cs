using System.Diagnostics;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Audio.Tests.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Skips unless <c>HARTSY_DUO_SPEECH_ROOT</c> names a folder holding <c>speech/recognizer</c> and
/// <c>speech/forced-aligner</c> (a Duo release bundle, or any folder laid out the same), so nothing is downloaded.</summary>
public sealed class Qwen3AsrWeightsFactAttribute : FactAttribute
{
    public Qwen3AsrWeightsFactAttribute(bool cuda)
    {
        if (Qwen3AsrDuoUserSpeechRealWeightsTests.MissingWeights() is { } missing)
        {
            Skip = $"SKIPPED: {missing}; the Qwen3-ASR real-weight run did not execute.";
        }
        else if (cuda && GpuDevices.CudaFailure is { } failure)
        {
            Skip = $"SKIPPED: no usable CUDA device ({failure}); the Qwen3-ASR CUDA run did not execute.";
        }
    }
}

/// <summary>Qwen3-ASR and Qwen3-ForcedAligner on the released weights and the saved user-speech clip: the whole-clip call Duo
/// makes, printed word by word beside the words and times of the clip's Whisper-base fixture, then the clip streamed through
/// the 0.708 s chunk transcriber.</summary>
/// <remarks>The Whisper times are another recogniser's, not ground truth: the comparison is printed, and only the words and
/// their order are asserted. No parity with upstream is claimed by these tests.</remarks>
public sealed class Qwen3AsrDuoUserSpeechRealWeightsTests(ITestOutputHelper output)
{
    private const string RootVariable = "HARTSY_DUO_SPEECH_ROOT";
    private const double LeadSeconds = 0.9;
    private const double TailSeconds = 2.0;

    internal static string? MissingWeights()
    {
        string? root = Environment.GetEnvironmentVariable(RootVariable);
        if (string.IsNullOrWhiteSpace(root)) return $"{RootVariable} is not set";
        (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.BundleFolders(root);
        foreach (string folder in (string[])[recognizer, aligner])
        {
            if (!File.Exists(Path.Combine(folder, "config.json"))) return $"{folder} has no config.json";
        }
        return null;
    }

    [Qwen3AsrWeightsFact(cuda: false)]
    [Trait("Category", "Integration")]
    public void Cpu_WholeClip_AndStream() => Run("cpu");

    /// <summary>The recogniser's config ties its head to the embedding but ships both; the engine reads the stored head, which
    /// is only the same model if every byte equals the embedding's.</summary>
    [Qwen3AsrWeightsFact(cuda: false)]
    [Trait("Category", "Integration")]
    public unsafe void Released_RecognizerHead_EqualsItsEmbedding()
    {
        (string recognizer, _) = Qwen3AsrDuoUserSpeechTranscriber.BundleFolders(Environment.GetEnvironmentVariable(RootVariable)!);
        string[] shards = Directory.GetFiles(recognizer, "*.safetensors");
        using CheckpointSource source = CheckpointSource.OpenShards(shards);
        Tensor head = source.Weights["thinker.lm_head.weight"];
        Tensor embed = source.Weights["thinker.model.embed_tokens.weight"];
        Assert.Equal(embed.Shape, head.Shape);
        Assert.Equal(embed.DType, head.DType);
        long bytes = Tensor.ComputeByteSize(head.Shape, head.DType);
        bool equal = new ReadOnlySpan<byte>(head.DataPointer, checked((int)bytes))
            .SequenceEqual(new ReadOnlySpan<byte>(embed.DataPointer, checked((int)bytes)));
        output.WriteLine($"lm_head equals embed_tokens byte for byte: {equal} ({bytes:N0} bytes each)");
        Assert.True(equal, "the stored lm_head differs from embed_tokens");
    }

    [Qwen3AsrWeightsFact(cuda: true)]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_WholeClip_AndStream() => Run("cuda");

    /// <summary>The towers' matrices in the checkpoint's BF16 against F32 towers, both on CUDA, over the saved clip: the same words, each start and
    /// end within one 80 ms timestamp class (the bound set before the first run), then the BF16 recogniser with the aligner on the CPU, held to the
    /// same bound. Prints what each placement put on the device and the decode times.</summary>
    [Qwen3AsrWeightsFact(cuda: true)]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_Bf16Towers_KeepTheF32WordsWithinOneClass()
    {
        (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.BundleFolders(Environment.GetEnvironmentVariable(RootVariable)!);
        using InferenceEngine engine = new("cuda");
        using CpuBackend cpu = new();
        float[] clip = DuoUserSpeechFixture.Clip();
        Qwen3AsrTranscription f32 = Heard(engine.ComputeBackend, engine.ComputeBackend, recognizer, aligner, DType.F32, clip, "F32 towers");
        Qwen3AsrTranscription bf16 = Heard(engine.ComputeBackend, engine.ComputeBackend, recognizer, aligner, DType.BF16, clip, "BF16 towers");
        Qwen3AsrTranscription cpuAligner = Heard(engine.ComputeBackend, cpu, recognizer, aligner, DType.BF16, clip, "BF16 towers, aligner on the CPU");
        foreach (Qwen3AsrTranscription reduced in (Qwen3AsrTranscription[])[bf16, cpuAligner])
        {
            Assert.Equal(f32.Text, reduced.Text);
            Assert.Equal(f32.Words.Select(w => w.Text), reduced.Words.Select(w => w.Text));
            for (int i = 0; i < f32.Words.Count; i++)
            {
                Assert.True(WordTimeBound.WithinOneClass(reduced.Words[i].StartSeconds, f32.Words[i].StartSeconds), $"word {i} start");
                Assert.True(WordTimeBound.WithinOneClass(reduced.Words[i].EndSeconds, f32.Words[i].EndSeconds), $"word {i} end");
            }
        }
    }

    private Qwen3AsrTranscription Heard(IBackend backend, IBackend alignerBackend, string recognizer, string aligner, DType tower, float[] clip,
        string label)
    {
        // The previous placement's freed bytes go back to the pool; trimmed, the device's use is what this one adds.
        backend.TrimMemoryPool();
        long before = Used(backend);
        using Qwen3AsrDuoUserSpeechTranscriber transcriber = Qwen3AsrDuoUserSpeechTranscriber.Open(backend, alignerBackend, recognizer, aligner, tower);
        using (DeviceGate.AcquireAll([backend, alignerBackend]))
        {
            transcriber.PlaceWeights();
        }
        long placed = Used(backend) - before;
        Qwen3AsrTranscription heard = default!;
        for (int run = 0; run < 2; run++)
        {
            Stopwatch watch = Stopwatch.StartNew();
            using (DeviceGate.AcquireAll([backend, alignerBackend]))
            {
                heard = transcriber.Recognizer.Transcribe(backend, alignerBackend, clip);
            }
            output.WriteLine($"{label}: placed {placed / 1e9:F3} GB on {backend.Device}; run {run} {watch.Elapsed.TotalMilliseconds:0} ms");
        }
        output.WriteLine($"{label}: '{heard.Text}' " + string.Join(' ', heard.Words.Select(w => $"{w.Text} {w.StartSeconds:0.000}-{w.EndSeconds:0.000}")));
        return heard;
    }

    private static long Used(IBackend backend)
    {
        DeviceMemoryUsage memory = backend.GetDeviceMemoryUsage();
        return memory.TotalBytes <= 0 ? 0 : memory.TotalBytes - memory.FreeBytes;
    }

    private void Run(string device)
    {
        (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.BundleFolders(Environment.GetEnvironmentVariable(RootVariable)!);
        using InferenceEngine engine = new(device);
        Stopwatch load = Stopwatch.StartNew();
        using Qwen3AsrDuoUserSpeechTranscriber transcriber = Qwen3AsrDuoUserSpeechTranscriber.Open(engine, recognizer, aligner);
        output.WriteLine($"device {device}, load {load.Elapsed.TotalSeconds:0.0} s");
        WholeClip(engine, transcriber);
        Stream(transcriber);
    }

    private void WholeClip(InferenceEngine engine, Qwen3AsrDuoUserSpeechTranscriber transcriber)
    {
        float[] clip = DuoUserSpeechFixture.Clip();
        (string Word, double Start, double End)[] reference = DuoUserSpeechFixture.ClipWords();
        Qwen3AsrTranscription heard = default!;
        for (int run = 0; run < 2; run++)
        {
            Stopwatch watch = Stopwatch.StartNew();
            using (DeviceGate.Acquire(engine.ComputeBackend))
            {
                heard = transcriber.Recognizer.Transcribe(engine.ComputeBackend, clip);
            }
            output.WriteLine($"whole clip run {run}: {watch.Elapsed.TotalMilliseconds:0} ms for {clip.Length / 16_000d:0.00} s of audio, "
                + $"{heard.GeneratedTokens} tokens, hit limit {heard.HitTokenLimit}");
        }
        output.WriteLine($"language '{heard.Language}', text '{heard.Text}'");
        output.WriteLine("word            qwen3 start-end      whisper-base start-end   d_start   d_end");
        for (int i = 0; i < Math.Max(heard.Words.Count, reference.Length); i++)
        {
            string ours = i < heard.Words.Count
                ? $"{heard.Words[i].Text,-14} {heard.Words[i].StartSeconds,6:0.000}-{heard.Words[i].EndSeconds,6:0.000}"
                : new string(' ', 28);
            string theirs = i < reference.Length ? $"{reference[i].Word,-10} {reference[i].Start,5:0.00}-{reference[i].End,5:0.00}" : string.Empty;
            string delta = i < heard.Words.Count && i < reference.Length
                ? $"{heard.Words[i].StartSeconds - reference[i].Start,8:+0.000;-0.000} {heard.Words[i].EndSeconds - reference[i].End,8:+0.000;-0.000}"
                : string.Empty;
            output.WriteLine($"{ours}   {theirs,-24} {delta}");
        }
        Assert.Equal(reference.Select(w => DuoUserSpeechFixture.Letters(w.Word)), heard.Words.Select(w => DuoUserSpeechFixture.Letters(w.Text)));
        for (int i = 1; i < heard.Words.Count; i++)
        {
            Assert.True(heard.Words[i].StartSeconds >= heard.Words[i - 1].StartSeconds, "word starts are not in order");
        }
        Assert.All(heard.Words, w => Assert.InRange(w.EndSeconds, w.StartSeconds, clip.Length / 16_000d + 0.08));
    }

    private static string Describe(DuoUserSpeechWord word) => $"{word.Text}@{word.StartSeconds:0.00}c{word.ChunkIndex}";

    private void Stream(Qwen3AsrDuoUserSpeechTranscriber transcriber)
    {
        float[] stream = DuoUserSpeechFixture.Stream(LeadSeconds, TailSeconds);
        List<DuoUserSpeechWord> finals = [];
        List<double> latencies = [];
        for (int offset = 0, index = 0; ; index++)
        {
            int length = DuoUserSpeechFixture.ChunkLength(index);
            if (offset + length > stream.Length) break;
            DuoUserSpeechChunk chunk = transcriber.Step(stream.AsSpan(offset, length));
            offset += length;
            latencies.Add(chunk.ElapsedMilliseconds);
            finals.AddRange(chunk.NewlyFinal);
            output.WriteLine($"chunk {chunk.ChunkIndex,2} [{chunk.StartSeconds:0.000}-{chunk.EndSeconds:0.000}] {chunk.ElapsedMilliseconds,7:0.0} ms "
                + $"skipped={chunk.DecodeSkipped} final=[{string.Join(' ', chunk.NewlyFinal.Select(Describe))}]");
            Assert.False(chunk.IsStandIn);
            Assert.Equal("qwen3-asr", chunk.Source);
        }
        finals.AddRange(transcriber.Flush());
        double[] decoded = [.. latencies.Where(ms => ms > 1d).Order()];
        output.WriteLine($"{latencies.Count} chunks, {decoded.Length} decoded; per-chunk ms median {decoded[decoded.Length / 2]:0.0}, "
            + $"max {decoded[^1]:0.0} (chunk clock 708 ms)");
        output.WriteLine("streamed final text: " + string.Join(' ', finals.Select(w => w.Text)));
        string text = DuoUserSpeechFixture.Letters(string.Concat(finals.Select(w => w.Text)));
        Assert.Contains("lights", text);
        Assert.Contains("kitchen", text);
        for (int i = 1; i < finals.Count; i++)
        {
            Assert.True(finals[i].ChunkIndex >= finals[i - 1].ChunkIndex, "words are not in chunk order");
        }
    }
}
