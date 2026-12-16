using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>A tiny random ACE Music V1 Flash audio decoder and the listening level against upstream (<c>tests/python-reference/dump_ace_flash_decoder_tiny.py</c>).</summary>
public sealed class AceFlashDecoderTests(ITestOutputHelper output)
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash", name);

    [Fact]
    public void Decoder_OnCpu_MatchesUpstream()
    {
        using CpuBackend cpu = new();
        Check(cpu, 5e-5);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Decoder_OnCudaWithExactProducts_MatchesUpstream()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        // Without the scope cuDNN's 3x3 convolutions round to TF32, as upstream's do on CUDA: 5.9e-3 on these random weights, 9e-4 on the released ones.
        using ExactGemmScope exact = new(cuda);
        Check(cuda, 5e-5);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Decoder_OnVulkan_MatchesUpstream()
    {
        using VulkanBackend vulkan = new();
        Check(vulkan, 5e-5);
    }

    [Theory]
    [InlineData(1, "mastered")]
    [InlineData(3, "clipped")]
    public void ListeningLevel_IsUpstreams(int louder, string expectedName)
    {
        using CheckpointSource expected = CheckpointSource.Open(Fixture("ace_flash_decoder_tiny_expected.safetensors"), new CheckpointOpenOptions());
        double want = expected.Weights["gain"].AsReadOnlySpan<double>()[0];
        int length = 48000 * 5 + 777;
        float[] left = new float[length], right = new float[length];
        for (int t = 0; t < length; t++)
        {
            double envelope = 0.2 + 0.8 * Math.Abs(Math.Sin(t / 30000.0));
            left[t] = (float)(envelope * (0.6 * Math.Sin(t * 0.031) + 0.5 * Math.Sin(t * 1.9)));
            right[t] = (float)(envelope * (0.4 * Math.Sin(t * 0.007) + 0.7 * Math.Sin(t * 0.43)));
        }
        Assert.Equal(want, AceFlashMaster.Gain(left, right), 1e-9);
        if (louder == 1)
            Assert.Equal((float)want, AceFlashMaster.Apply(left, right));
        else
            foreach (float[] channel in (float[][])[left, right]) AceFlashMaster.SoftClip(channel, (float)(louder * want));
        ReadOnlySpan<float> samples = expected.Weights[expectedName].AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < samples.Length / 2; i++)
            worst = Math.Max(worst, Math.Max(Math.Abs(samples[2 * i] - left[70 * i]), Math.Abs(samples[2 * i + 1] - right[70 * i])));
        output.WriteLine($"largest difference {worst:E2}");
        Assert.True(worst < 2e-6, $"largest difference {worst:E2}");
    }

    [Fact]
    public void Silence_KeepsItsLevel()
    {
        float[] left = new float[100], right = new float[100];
        Assert.Equal(1f, AceFlashMaster.Apply(left, right));
        Assert.Equal(1f, AceFlashMaster.Apply([], []));
        Assert.All(left, v => Assert.Equal(0f, v));
    }

    private void Check(IBackend backend, double bound)
    {
        using CheckpointSource weights = CheckpointSource.Open(Fixture("ace_flash_decoder_tiny.safetensors"), new CheckpointOpenOptions());
        using CheckpointSource expected = CheckpointSource.Open(Fixture("ace_flash_decoder_tiny_expected.safetensors"), new CheckpointOpenOptions());
        using AceFlashDecoder decoder = AceFlashDecoder.Load(weights.Weights, 12, 4);
        Tensor rows = expected.Weights["latents"];
        using Tensor latents = new(new TensorShape(1, rows.Shape[0], rows.Shape[1]), DType.F32);
        rows.AsReadOnlySpan<float>().CopyTo(latents.AsSpan<float>());
        (float[] left, float[] right) = decoder.Decode(backend, latents);
        Assert.Equal(rows.Shape[0] * AceFlashDecoder.SamplesPerFrame, left.Length);
        ReadOnlySpan<float> pcm = expected.Weights["pcm"].AsReadOnlySpan<float>();
        double error = 0, energy = 0;
        for (int i = 0; i < pcm.Length / 2; i++)
        {
            error += Math.Pow(pcm[2 * i] - left[7 * i], 2) + Math.Pow(pcm[2 * i + 1] - right[7 * i], 2);
            energy += Math.Pow(pcm[2 * i], 2) + Math.Pow(pcm[2 * i + 1], 2);
        }
        string report = $"relRMS {Math.Sqrt(error / energy):E2}";
        output.WriteLine(report);
        Assert.True(Math.Sqrt(error / energy) < bound, report);
    }
}
