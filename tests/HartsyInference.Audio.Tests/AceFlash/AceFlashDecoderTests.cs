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

/// <summary>A tiny random ACE Music V1 Flash audio decoder and the listening level against upstream
/// (<c>tests/python-reference/dump_ace_flash_decoder_tiny.py</c>).</summary>
public sealed class AceFlashDecoderTests(ITestOutputHelper output)
{
    private static CheckpointSource Open(string name) =>
        CheckpointSource.Open(Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash", name), new CheckpointOpenOptions());

    private static CheckpointSource Expected() => Open("ace_flash_decoder_tiny_expected.safetensors");

    /// <summary>Several chunks, less than one, and exactly one.</summary>
    [Theory]
    [InlineData(23, "pcm")]
    [InlineData(1, "pcm_1")]
    [InlineData(12, "pcm_12")]
    public void Decoder_OnCpu_MatchesUpstream(int frames, string name)
    {
        using CpuBackend cpu = new();
        Check(cpu, 5e-5, frames, name);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Decoder_OnCuda_MatchesUpstream()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        // CUDA rounds its products to TF32 by default, which random weights amplify; exact products show that nothing else differs.
        Check(cuda, 1e-2);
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

    /// <summary>The ComfyUI file holds the same weights under another prefix, channels first.</summary>
    [Fact]
    public void TheComfyLayout_GivesTheSameSamples()
    {
        using CpuBackend cpu = new();
        using CheckpointSource weights = Open("ace_flash_decoder_tiny.safetensors"), expected = Expected();
        Dictionary<string, Tensor> comfy = weights.Weights.ToDictionary(w => "vae." + w.Key, w => ChannelsFirst(w.Key, w.Value));
        try
        {
            using AceFlashDecoder release = AceFlashDecoder.Load(weights.Weights, 12, 4), other = AceFlashDecoder.Load(comfy, 12, 4);
            using Tensor latents = Latents(expected.Weights["latents"], 2);
            (float[] left, float[] right) = release.Decode(cpu, latents);
            (float[] otherLeft, float[] otherRight) = other.Decode(cpu, latents);
            Assert.Equal(left, otherLeft);
            Assert.Equal(right, otherRight);
        }
        finally
        {
            foreach (Tensor tensor in comfy.Values) tensor.Dispose();
        }
    }

    /// <summary>Without its projection a block whose channels do not change would still run, and give wrong audio.</summary>
    [Theory]
    [InlineData("decoder_stream.2.projection.weight")]
    [InlineData("pre_split_block.conv1.bias")]
    [InlineData("bottleneck_block.act2.inverse_beta")]
    [InlineData("output_conv.weight")]
    public void ACheckpointThatMissesATensor_IsRefused(string name)
    {
        using CheckpointSource weights = Open("ace_flash_decoder_tiny.safetensors");
        Dictionary<string, Tensor> some = weights.Weights.Where(w => w.Key != name).ToDictionary();
        Assert.Contains(name, Assert.Throws<InvalidDataException>(() => AceFlashDecoder.Load(some)).Message);
    }

    [Fact]
    public void LatentsItCannotDecode_AreRefused()
    {
        using CpuBackend cpu = new();
        using CheckpointSource weights = Open("ace_flash_decoder_tiny.safetensors");
        using AceFlashDecoder decoder = AceFlashDecoder.Load(weights.Weights);
        using Tensor half = new(new TensorShape(1, 2, 128), DType.BF16), narrow = new(new TensorShape(1, 2, 64), DType.F32);
        Assert.Throws<NotSupportedException>(() => decoder.Decode(cpu, half));
        Assert.Throws<ArgumentException>(() => decoder.Decode(cpu, narrow));
    }

    [Theory]
    [InlineData(1, "mastered")]
    [InlineData(3, "clipped")]
    public void ListeningLevel_IsUpstreams(int louder, string expectedName)
    {
        using CheckpointSource expected = Expected();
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
        {
            double error = Math.Max(Math.Abs(samples[2 * i] - left[70 * i]), Math.Abs(samples[2 * i + 1] - right[70 * i]));
            worst = Math.Max(worst, error);
        }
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

    private static Tensor Latents(Tensor rows, int frames)
    {
        Tensor latents = new(new TensorShape(1, frames, rows.Shape[1]), DType.F32);
        rows.AsReadOnlySpan<float>()[..latents.AsSpan<float>().Length].CopyTo(latents.AsSpan<float>());
        return latents;
    }

    /// <summary>The release keeps convolutions as <c>[out, rows, columns, in]</c>; the ComfyUI file as PyTorch does.</summary>
    private static Tensor ChannelsFirst(string name, Tensor source)
    {
        TensorShape shape = source.Shape;
        if (shape.Rank == 2 && name.EndsWith("weight", StringComparison.Ordinal))
            shape = name.StartsWith("bottleneck", StringComparison.Ordinal) ? new(shape[0], shape[1], 1) : new(shape[0], shape[1], 1, 1);
        bool convolution = source.Shape.Rank == 4, transposed = name.Contains("transposed", StringComparison.Ordinal);
        if (convolution) shape = transposed ? new(shape[3], shape[0], shape[1], shape[2]) : new(shape[0], shape[3], shape[1], shape[2]);
        Tensor result = new(shape, DType.F32);
        ReadOnlySpan<float> from = source.AsReadOnlySpan<float>();
        Span<float> to = result.AsSpan<float>();
        if (!convolution)
        {
            from.CopyTo(to);
            return result;
        }
        int outer = (int)source.Shape[0], taps = (int)(source.Shape[1] * source.Shape[2]), inner = (int)source.Shape[3];
        for (int i = 0; i < from.Length; i++)
        {
            int channel = i % inner, tap = i / inner % taps, o = i / inner / taps;
            to[(transposed ? channel * outer + o : o * inner + channel) * taps + tap] = from[i];
        }
        return result;
    }

    private void Check(IBackend backend, double bound, int frames = 23, string name = "pcm")
    {
        using CheckpointSource weights = Open("ace_flash_decoder_tiny.safetensors"), expected = Expected();
        using AceFlashDecoder decoder = AceFlashDecoder.Load(weights.Weights, 12, 4);
        using Tensor latents = Latents(expected.Weights["latents"], frames);
        (float[] left, float[] right) = decoder.Decode(backend, latents);
        Assert.Equal(frames * AceFlashDecoder.SamplesPerFrame, left.Length);
        ReadOnlySpan<float> pcm = expected.Weights[name].AsReadOnlySpan<float>();
        double error = 0, energy = 0;
        for (int i = 0; i < pcm.Length / 2; i++)
        {
            error += Math.Pow(pcm[2 * i] - left[7 * i], 2) + Math.Pow(pcm[2 * i + 1] - right[7 * i], 2);
            energy += Math.Pow(pcm[2 * i], 2) + Math.Pow(pcm[2 * i + 1], 2);
        }
        string report = $"{frames} frames: relRMS {Math.Sqrt(error / energy):E2}";
        output.WriteLine(report);
        Assert.True(Math.Sqrt(error / energy) < bound, report);
    }
}
