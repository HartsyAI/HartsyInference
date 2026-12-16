using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Times denoise steps of the released PixVid 1.3B model at its own size (21 frames of 832x480, guidance on), then one more step under the
/// stage profiler. The text features are zeros: they do not change the work. <c>tests/python-reference/pixvid/bench_sampling.py</c> times
/// the same steps in upstream's code. Set <c>HARTSY_PIXVID_1P3B</c>.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class PixVidSamplingSpeedTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_PIXVID_1P3B";
    private const int Width = 832, Height = 480, Frames = 21, Steps = 3;

    /// <summary>Without the cache of converted weights, as the recipe runs.</summary>
    [CudaRealWeightsFact(Weights)]
    public void Cuda() => Time(() =>
    {
        IBackend backend = GpuDevices.OpenCuda();
        backend.CacheWeightCasts = false;
        return backend;
    });

    [VulkanRealWeightsFact(Weights)]
    public void Vulkan() => Time(GpuDevices.OpenVulkan);

    private void Time(Func<IBackend> open)
    {
        using IBackend backend = open();
        using PixVidReference reference = new(Environment.GetEnvironmentVariable(Weights)!, Path.Combine(PixVidReference.FixtureDirectory, "sampling.safetensors"));
        using ConvPixelHead head = new(reference.Config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(reference.Weights));
        using WanVideoTransformer transformer = new(reference.Config) { OutputHead = head };
        transformer.LoadWeights(reference.Weights);
        PixVidRelease release = new("t2v-1p3b-480p", 15, 0.05f, Width, Height, Frames);
        using PixelVideoPipeline pipeline = new(backend, transformer, reference.Config, PixVidRecipe.ConfigFor(release, reference.Weights));
        using Tensor text = new(new TensorShape(WanVideoRecipe.TokenLength, PixVidRecipe.TextDim), DType.F32);
        text.AsSpan<float>().Clear();

        Stopwatch watch = Stopwatch.StartNew();
        Run(Steps, (step, _) =>
        {
            backend.Sync();
            output.WriteLine($"step {step + 1}: {watch.Elapsed.TotalSeconds:F2} s, {head.FramesPerChunk} frames a chunk, {backend.FreeMemoryBytes() >> 20} MB free");
            watch.Restart();
        });
        using (KnobProfile.Create("pixvid-stages").With(EngineKnobs.StageProfile, true).Push())
        {
            StageProfiler.Reset();
            Run(1, null);
            output.WriteLine(StageProfiler.Report());
        }

        void Run(int steps, Action<int, Tensor>? onSample)
        {
            VideoGenerationRequest request = new()
            {
                Prompt = "", Steps = steps, CfgScale = 4f, Width = Width, Height = Height, NumFrames = Frames, Seed = 1,
            };
            pipeline.Denoise(text, text, request, null, default, onSample).Dispose();
        }
    }
}
