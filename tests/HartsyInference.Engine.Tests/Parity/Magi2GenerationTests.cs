using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Parity;

public sealed class Magi2GenerationTests(ITestOutputHelper log)
{
    [Theory]
    [InlineData(0.24, 2, 11)]
    [InlineData(10, 63, 431)]
    public void SynchronizesAudioToDecodedFrames(double seconds, int video, int audio) =>
        Assert.Equal((video, audio), Magi2Sampler.Lengths(seconds));

    [RealWeightsFact("MAGI2_TEXT")]
    [Trait("Category", "GpuIntegration")]
    public void EncodeText()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.CacheWeightCasts = false;
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable("MAGI2_TEXT")!, 256);
        using Tensor text = Magi2PromptEncoder.Encode(cuda, model, "Rain");
        log.WriteLine($"Text {text.Shape}");
        Assert.Equal(5120, text.Shape[1]);
        Assert.True(text.Shape[0] >= 3);
        Assert.All(text.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Save("text", text);
    }

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_FEATURES")]
    [Trait("Category", "Integration")]
    public void Sample()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet features = ShardedSafeTensorSet.OpenFiles([Environment.GetEnvironmentVariable("MAGI2_FEATURES")!]);
        using Tensor text = features.ReadTensor("text");
        using CpuBackend backend = new();
        (int v, int a) = Magi2Sampler.Lengths(0.24);
        using Tensor video = new(new TensorShape([1, 48, v, 2, 2]), DType.F32);
        using Tensor audio = new(new TensorShape(a, 64), DType.F32);
        Magi2Sampler.Sample(backend, source, text, video, audio, 42, steps: 1, hostExpertBytes: 128L << 20);
        Assert.All(video.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Assert.All(audio.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Save("video", video);
        Save("audio", audio);
    }

    private static void Save(string name, Tensor value)
    {
        if (Environment.GetEnvironmentVariable("MAGI2_ARTIFACTS") is not { } dir)
            return;
        Directory.CreateDirectory(dir);
        SafeTensorsWriter.Save(Path.Combine(dir, name + ".safetensors"), new Dictionary<string, Tensor> { [name] = value });
    }
}
