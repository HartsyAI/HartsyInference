using System.Diagnostics;
using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Use a real model and device sweep with a deterministic allocation failure at the generation boundary.
/// The test never intentionally exhausts shared GPU memory.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class GenerationOomRecoveryTests(ITestOutputHelper output)
{
    private const string ModelVariable = "HARTSY_OOM_MODEL";

    [RealWeightsFact(ModelVariable)]
    public async Task SamePromptAfterOom_RebuildsAndMatchesUninterruptedGeneration()
    {
        string family = Environment.GetEnvironmentVariable("HARTSY_OOM_FAMILY") ?? "sd15";
        string device = Environment.GetEnvironmentVariable("HARTSY_OOM_DEVICE") ?? "cuda:0";
        string path = Environment.GetEnvironmentVariable(ModelVariable)!;
        ModelSpec model = ModelResolver.Resolve(family, path, Modality.Image);
        int size = family == "f-lite" ? 768 : 512;
        ImageRequest request = new()
        {
            Prompt = "A red fox sitting in a snowy pine forest, soft morning light",
            Seed = 42, Width = size, Height = size, Steps = 20, CfgScale = 7.5f,
        };
        using InferenceEngine engine = new(device);
        Assert.True(engine.Backend.Device.IsGpu);
        output.WriteLine($"{family} {path}, {device}, {size}x{size}, seed {request.Seed}, {request.Steps} steps");
        byte[] expected = await Generate("control");
        for (int attempt = 1; attempt <= 2; attempt++)
        {
            LeasedRecipe held = engine.GetOrConstructRecipeLeased(model, request);
            // Some recipes evict their own denoiser after decoding. A known resident weight distinguishes
            // an actual device sweep from an empty cache that merely stayed empty.
            using Tensor marker = new(new TensorShape(1024), DType.F32);
            marker.AsSpan<float>().Fill(1f);
            using (held.Lease)
            {
                engine.Backend.PreloadWeights([marker]);
                Assert.True(engine.Backend.IsWeightResident(marker));
                OutOfVramException failure = new(4096, 0);
                Assert.Same(failure, Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw failure)));
                Assert.Single(engine.LoadedPipelineKeys);
                Assert.True(engine.Backend.IsWeightResident(marker));
            }
            Assert.Empty(engine.LoadedPipelineKeys);
            Assert.False(engine.Backend.IsWeightResident(marker));
            DeviceMemoryUsage released = engine.Backend.GetDeviceMemoryUsage();
            output.WriteLine($"after sweep {attempt}, {released.Describe()}");
            Assert.Equal(0, released.WeightBytes);
            Assert.Equal(0, released.ActivationBytes);
            byte[] actual = await Generate($"recovered-{attempt}");
            LeasedRecipe next = engine.GetOrConstructRecipeLeased(model, request);
            using (next.Lease) Assert.NotSame(held.Pipeline, next.Pipeline);
            Assert.Equal(expected, actual);
        }

        async Task<byte[]> Generate(string label)
        {
            Stopwatch clock = Stopwatch.StartNew();
            ImageResult result = await engine.Images.GenerateAsync(model, request);
            clock.Stop();
            Assert.Equal(size, result.Width);
            Assert.Equal(size, result.Height);
            Assert.Equal(size * size * 3, result.Rgb.Length);
            Assert.True(result.Rgb.AsSpan().ContainsAnyExcept(result.Rgb[0]), "Uniform image.");
            string hash = Convert.ToHexString(SHA256.HashData(result.Rgb));
            output.WriteLine($"{label} {clock.Elapsed.TotalSeconds:F2}s, {engine.Backend.GetDeviceMemoryUsage().Describe()}, RGB SHA256 {hash}");
            if (Environment.GetEnvironmentVariable("HARTSY_OOM_CAPTURE_DIR") is { Length: > 0 } dir)
            {
                Directory.CreateDirectory(dir);
                using FileStream file = File.Open(Path.Combine(dir, label + ".png"), FileMode.CreateNew);
                file.Write(PngEncoder.Encode(result.Rgb, result.Width, result.Height));
            }
            return result.Rgb;
        }
    }
}
