using System.Diagnostics;
using HartsyInference.Audio.Cache;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Skips unless whisper-base is already in the model cache, so a missing model never starts a download.</summary>
public sealed class WhisperBaseCachedFactAttribute : FactAttribute
{
    public WhisperBaseCachedFactAttribute()
    {
        if (!File.Exists(WhisperDuoUserSpeechRealWeightsTests.WeightsPath))
        {
            Skip = "SKIPPED: whisper-base is not in the model cache; the real-weight user-speech run did not execute.";
        }
    }
}

/// <summary>Skips unless whisper-base is already in the model cache and a CUDA device opens.</summary>
public sealed class WhisperBaseOnCudaFactAttribute : FactAttribute
{
    public WhisperBaseOnCudaFactAttribute()
    {
        if (!File.Exists(WhisperDuoUserSpeechRealWeightsTests.WeightsPath))
        {
            Skip = "SKIPPED: whisper-base is not in the model cache; the CUDA user-speech smoke did not run.";
        }
        else if (GpuDevices.CudaFailure is { } failure)
        {
            Skip = $"SKIPPED: no usable CUDA device ({failure}); the CUDA user-speech smoke did not run.";
        }
    }
}

/// <summary>The Whisper stand-in on real weights and a real speech clip: the clip streams through in 0.708 s chunks and
/// the words come out final, once each, in order, with times inside the stream. Prints the latency of every step.</summary>
/// <remarks>Needs whisper-base already cached. The CPU fact is Integration; the CUDA fact is the GpuIntegration smoke and
/// is reported as skipped when no CUDA device opens. Neither claims parity with Qwen3-ASR.</remarks>
public sealed class WhisperDuoUserSpeechRealWeightsTests(ITestOutputHelper output)
{
    internal static string WeightsPath { get; } =
        Path.Combine(AudioModelCache.CacheRoot, "stt", "openai--whisper-base", "model.safetensors");

    // Silence before the speech and after it, so the first word is not at the stream's edge and the last one commits.
    private const double LeadSeconds = 0.9;
    private const double TailSeconds = 2.0;

    [WhisperBaseCachedFact]
    [Trait("Category", "Integration")]
    public async Task Cpu_StreamsTheClipAsFinalWordsInOrder()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        await RunClipAsync(engine);
    }

    [WhisperBaseOnCudaFact]
    [Trait("Category", "GpuIntegration")]
    public async Task Cuda_StreamsTheClipAsFinalWordsInOrder_AndReportsPerChunkLatency()
    {
        using InferenceEngine engine = new InferenceEngine("cuda");
        await RunClipAsync(engine);
    }

    /// <summary>The model folder opened as a Duo conversation selects it (<c>--speech-model</c> naming the folder): read from disk, never through
    /// the registry by id, which refused a folder with "No transcription model ... is registered" (GPU box, job J2).</summary>
    [WhisperBaseCachedFact]
    [Trait("Category", "Integration")]
    public async Task Cpu_OpensFromTheModelFolder_AsADuoConversationSelectsIt()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        DuoSpeechSelection selection = DuoSpeechSelection.Resolve(null, Path.GetDirectoryName(WeightsPath)!);
        Assert.Null(selection.WhisperRepo);
        using IDuoUserSpeechTranscriber transcriber = await selection.OpenAsync(engine, CancellationToken.None);
        RunClip(transcriber);
    }

    private async Task RunClipAsync(InferenceEngine engine)
    {
        using WhisperDuoUserSpeechTranscriber transcriber = await WhisperDuoUserSpeechTranscriber.OpenAsync(engine);
        RunClip(transcriber);
    }

    private void RunClip(IDuoUserSpeechTranscriber transcriber)
    {
        float[] stream = DuoUserSpeechFixture.Stream(LeadSeconds, TailSeconds);
        List<DuoUserSpeechWord> finals = [];
        List<double> latencies = [];
        int chunks = 0;
        for (int offset = 0, index = 0; offset < stream.Length; index++)
        {
            int length = DuoUserSpeechFixture.ChunkLength(index);
            if (offset + length > stream.Length)
            {
                break;
            }
            DuoUserSpeechChunk chunk = transcriber.Step(stream.AsSpan(offset, length));
            offset += length;
            chunks++;
            latencies.Add(chunk.ElapsedMilliseconds);
            finals.AddRange(chunk.NewlyFinal);
            output.WriteLine($"chunk {chunk.ChunkIndex,2} [{chunk.StartSeconds:0.000}-{chunk.EndSeconds:0.000}] "
                + $"{chunk.ElapsedMilliseconds,7:0.0} ms skipped={chunk.DecodeSkipped} text='{chunk.Text}' "
                + $"final=[{string.Join(' ', chunk.NewlyFinal.Select(word => $"{word.Text}@{word.StartSeconds:0.00}c{word.ChunkIndex}"))}]");
            Assert.True(chunk.IsStandIn);
            Assert.Equal("whisper-stopgap", chunk.Source);
        }
        finals.AddRange(transcriber.Flush());

        double[] decoded = latencies.Where(ms => ms > 1d).OrderBy(ms => ms).ToArray();
        output.WriteLine($"{chunks} chunks, {decoded.Length} decoded; per-chunk ms: median {decoded[decoded.Length / 2]:0.0}, "
            + $"max {decoded[^1]:0.0}, mean {decoded.Average():0.0} (chunk clock 708 ms)");
        output.WriteLine("final text: " + string.Join(' ', finals.Select(word => word.Text)));

        Assert.NotEmpty(finals);
        Assert.All(finals, word => Assert.True(word.IsFinal));
        double streamSeconds = stream.Length / 16_000d;
        for (int i = 0; i < finals.Count; i++)
        {
            Assert.InRange(finals[i].StartSeconds, 0d, streamSeconds);
            Assert.True(finals[i].EndSeconds >= finals[i].StartSeconds);
            Assert.True(finals[i].StartSeconds >= LeadSeconds - 0.5, $"'{finals[i].Text}' starts inside the leading silence");
            if (i > 0)
            {
                Assert.True(finals[i].ChunkIndex >= finals[i - 1].ChunkIndex, "words are not in chunk order");
                Assert.True(finals[i].StartSeconds + 0.1 >= finals[i - 1].StartSeconds, "words are not in time order");
            }
        }
        string text = DuoUserSpeechFixture.Letters(string.Concat(finals.Select(word => word.Text)));
        Assert.Contains("lights", text);
        Assert.Contains("kitchen", text);
    }
}
