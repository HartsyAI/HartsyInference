using HartsyInference.Audio.Models.QwenTts;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests;

/// <summary>Real codec output across the streaming attention window on CUDA.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen3TtsVocoderRealWeightsTests(ITestOutputHelper log)
{
    [CudaRealWeightsFact("QWEN3_TTS_CODEC")]
    public void StreamingFramesMatchTheFullDecode()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(RealWeightsFactAttribute.Resource("QWEN3_TTS_CODEC"));
        Dictionary<string, Tensor> weights = loader.GetAllTensors();
        using Qwen3TtsVocoder vocoder = new(Qwen3TtsVocoderConfig.Default);
        vocoder.LoadWeights(weights);
        using IBackend backend = GpuDevices.OpenCuda();
        backend.PreloadWeights(vocoder.EnumerateWeights().ToArray());
        const int frames = 193;
        int[,] grid = new int[16, frames];
        for (int q = 0; q < 16; q++)
            for (int t = 0; t < frames; t++) grid[q, t] = ((q * 137) + (t * 97)) % 2048;

        float[] full = vocoder.Decode(backend, grid);
        using Qwen3TtsVocoderStreamState state = vocoder.CreateStreamState();
        List<float> stream = [];
        for (int t = 0; t < frames; t++)
        {
            int[,] single = new int[16, 1];
            for (int q = 0; q < 16; q++) single[q, 0] = grid[q, t];
            stream.AddRange(vocoder.DecodeStreaming(backend, single, state));
        }

        Assert.Equal(frames * 1920, full.Length);
        Assert.Equal(full.Length, stream.Count);
        double sumError = 0, sumReference = 0, maxError = 0;
        for (int i = 0; i < full.Length; i++)
        {
            Assert.True(float.IsFinite(full[i]) && float.IsFinite(stream[i]), $"Non-finite sample {i}.");
            double delta = full[i] - stream[i];
            maxError = Math.Max(maxError, Math.Abs(delta));
            sumError += delta * delta;
            sumReference += (double)full[i] * full[i];
        }
        Assert.True(sumReference > 0, "The full decode is silent.");
        double relative = Math.Sqrt(sumError / sumReference);
        log.WriteLine($"max absolute error {maxError:R}; relative RMS {relative:R}; {full.Length} samples");
        Assert.True(maxError <= 1e-4 && relative <= 1e-4, "Streaming differs from the full decode.");
    }
}
