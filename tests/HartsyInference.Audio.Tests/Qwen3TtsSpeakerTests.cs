using HartsyInference.Audio.Models.QwenTts;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends.Cpu;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class Qwen3TtsSpeakerTests
{
    [Theory]
    [InlineData(true, 1024)]
    [InlineData(false, 2048)]
    public void BaseSpeakerVectorMatchesTheTalker(bool small, int width)
    {
        Qwen3TtsConfig cfg = small ? Qwen3TtsConfig.Default_0_6B : Qwen3TtsConfig.Default_1_7B;
        using Qwen3TtsPipeline pipeline = new(cfg);
        Assert.Equal(width, pipeline.Ecapa.EmbeddingDim);
        Assert.Equal(cfg.Talker.HiddenSize, pipeline.Ecapa.EmbeddingDim);
    }

    [Fact]
    public void CancelledStreamsStopBeforeLoadingWeightsOrProcessingReferenceAudio()
    {
        using Qwen3TtsPipeline pipeline = new(Qwen3TtsConfig.Default_0_6B);
        using CancellationTokenSource source = new();
        source.Cancel();
        CpuBackend backend = new();
        int[] text = [1];
        float[] reference = [0];
        Action<float[]> audio = _ => throw new InvalidOperationException("Cancelled stream emitted audio.");
        Assert.Throws<OperationCanceledException>(() => pipeline.StreamCustomVoice(backend, text, 3061, audio, cancel: source.Token));
        Assert.Throws<OperationCanceledException>(() => pipeline.StreamVoiceDesign(backend, text, audio, cancel: source.Token));
        Assert.Throws<OperationCanceledException>(() => pipeline.StreamVoiceClone(backend, text, reference, audio, cancel: source.Token));
    }
}
