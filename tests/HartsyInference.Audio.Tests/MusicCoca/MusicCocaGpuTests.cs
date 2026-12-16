using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>The MusicCoCa text path on the GPU backends with the real weights: every stage against upstream and
/// against the CPU, two prompts on one loaded model with its weights preloaded, and a Vulkan run that either matches
/// or refuses clearly. Skipped without the weights or the device.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MusicCocaGpuTests
{
    // F32 with exact GEMMs on both sides; the CPU itself is within 2e-5 of upstream.
    private const double CpuTolerance = 1e-4;

    private readonly ITestOutputHelper _output;

    public MusicCocaGpuTests(ITestOutputHelper output) => _output = output;

    [CudaPresentFileFact(MusicCocaGoldenTests.Probe)]
    public void Cuda_EveryStageMatchesUpstreamAndTheCpu()
    {
        MusicCocaStages.Reference reference = MusicCocaStages.Load();
        MusicCocaStages.Outputs cpu = MusicCocaStages.Run(new CpuBackend(), reference);
        MusicCocaStages.Outputs cuda;
        using (IBackend backend = GpuDevices.OpenCuda())
        {
            cuda = MusicCocaStages.Run(backend, reference);
        }

        MusicCocaStages.AssertMatchesUpstream(cuda, reference, _output);
        MusicCocaStages.AssertSame(cuda, cpu, CpuTolerance, _output);
    }

    [CudaPresentFileFact(MusicCocaGoldenTests.Probe)]
    public void Cuda_TwoPromptsOnOneLoadedModelWithPreloadedWeights_ThenDispose()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        MusicCocaTextModel model = new(MusicCocaGoldenTests.Directory);
        try
        {
            backend.PreloadWeights([.. model.EnumerateWeights()]);
            foreach ((string prompt, int[] plain, int[] mapped) in MusicCocaGoldenTests.Goldens.Take(2))
            {
                int[] tokens = model.Tokenize(backend, model.Embed(backend, prompt));
                int[] mappedTokens = model.Tokenize(backend, model.Embed(backend, prompt, mapperSeed: 0));
                _output.WriteLine($"{prompt}: [{string.Join(',', tokens)}] mapper [{string.Join(',', mappedTokens)}]");
                Assert.Equal(plain, tokens);
                Assert.Equal(mapped, mappedTokens);
            }
        }
        finally
        {
            model.Dispose();
        }

        // The model's mapping is gone; the backend must still run and dispose cleanly afterwards.
        using MusicCocaTextModel again = new(MusicCocaGoldenTests.Directory);
        (string first, int[] expected, _) = MusicCocaGoldenTests.Goldens[0];
        Assert.Equal(expected, again.Tokenize(backend, again.Embed(backend, first)));
    }

    [VulkanPresentFileFact(MusicCocaGoldenTests.Probe)]
    public void Vulkan_EveryStageMatchesUpstreamOrRefusesClearly()
    {
        MusicCocaStages.Reference reference = MusicCocaStages.Load();
        MusicCocaStages.Outputs vulkan;
        try
        {
            using IBackend backend = GpuDevices.OpenVulkan();
            vulkan = MusicCocaStages.Run(backend, reference);
        }
        catch (NotSupportedException refused)
        {
            _output.WriteLine($"Vulkan refused: {refused.GetType().Name}: {refused.Message}");
            Assert.False(string.IsNullOrWhiteSpace(refused.Message), "A refusal must say what is not supported.");
            return;
        }

        MusicCocaStages.AssertMatchesUpstream(vulkan, reference, _output);
        MusicCocaStages.AssertSame(vulkan, MusicCocaStages.Run(new CpuBackend(), reference), CpuTolerance, _output);
    }
}
