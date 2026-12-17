using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.SpectroStream;

/// <summary>The streaming SpectroStream decoder on the GPU backends against the CPU and upstream, with the tiny codec and
/// the real one. Skipped without the device or the weights. A Vulkan refusal with NotSupportedException counts as clear.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class SpectroStreamGpuTests
{
    // Same op sequence as the CPU; GPU GEMM and conv kernels sum in a different order.
    private const double CpuTolerance = 1e-4;

    private readonly ITestOutputHelper _output;

    public SpectroStreamGpuTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void Cuda_TinyCodec_MatchesTheCpuAndStreamsLikeTheWhole()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        AssertTinyMatchesCpu(backend, "cuda");
    }

    [VulkanDeviceFact]
    public void Vulkan_TinyCodec_MatchesTheCpuOrRefusesClearly()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        try
        {
            AssertTinyMatchesCpu(backend, "vulkan");
        }
        catch (NotSupportedException refusal)
        {
            _output.WriteLine($"Vulkan refused: {refusal.Message}");
        }
    }

    [CudaPresentFileFact(SpectroStreamFixtures.DecoderProbe)]
    public void Cuda_RealDecoder_MatchesUpstream()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamConfig.MagentaRt3, SpectroStreamFixtures.DecoderProbe);
        backend.PreloadWeights([.. decoder.EnumerateWeights()]);
        foreach (string name in new[] { "silent", "random" })
        {
            SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_real_reference.safetensors", name);
            float[] wave = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: true);
            Assert.True(SpectroStreamFixtures.MaxAbs(wave, reference.Wave, $"cuda {name} wave", _output) < 1e-3);
        }
    }

    private void AssertTinyMatchesCpu(IBackend backend, string label)
    {
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_tiny_reference.safetensors", "tiny");
        float[] cpu = SpectroStreamFixtures.Decode(new CpuBackend(), decoder, reference.Codes, reference.Levels, 1, raw: true);
        float[] streamed = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: true);
        float[] whole = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 7, raw: true);

        Assert.True(SpectroStreamFixtures.MaxAbs(streamed, cpu, $"{label} vs cpu", _output) < CpuTolerance);
        Assert.True(SpectroStreamFixtures.MaxAbs(whole, streamed, $"{label} whole vs streamed", _output) < CpuTolerance);
        Assert.True(SpectroStreamFixtures.MaxAbs(streamed, reference.Wave, $"{label} vs upstream", _output) < 1e-3);
    }
}
