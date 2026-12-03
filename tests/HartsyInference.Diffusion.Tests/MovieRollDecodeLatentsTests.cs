using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Video;
using Xunit;
using Xunit.Abstractions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Decodes the clean latents of a reference rollout with the engine's VAE and writes the frames as PNGs: how to see what upstream's rollout made
/// (<c>dump_movieroll_real_rollout.py --speed</c> writes <c>latents.safetensors</c>) beside the engine's own frames. The decode is the pipeline's own: the latent
/// divided by the scaling factor, in the chunks the pipeline's activation budget picks (<see cref="MovieRollPipeline.DecodeActivationBytes"/>), on the CUDA device.
/// Environment: <c>MOVIEROLL_VAE_PATH</c> the released <c>diffusion_pytorch_model.safetensors</c>, <c>MOVIEROLL_LATENTS</c> a safetensors file with a <c>latents</c>
/// tensor <c>[1, 32, T, H, W]</c>. Optional: <c>MOVIEROLL_DECODE_OUT</c> the folder for <c>frame-0001.png</c> and on (default: a <c>decoded</c> folder beside the
/// latent file), <c>MOVIEROLL_DECODE_CHUNK</c> the latent frames per decode chunk (default: the pipeline's rule). Not a test of anything: it asserts the frame count, and is skipped (reported, not passed) when an input is unset or no CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MovieRollDecodeLatentsTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("MOVIEROLL_VAE_PATH", "MOVIEROLL_LATENTS")]
    public void CudaDecode_WritesTheFramesOfALatentFile()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        using SafeTensorsLoader weights = new();
        weights.Load(Environment.GetEnvironmentVariable("MOVIEROLL_VAE_PATH")!);
        using SafeTensorsLoader file = new();
        file.Load(Environment.GetEnvironmentVariable("MOVIEROLL_LATENTS")!);
        string outDirectory = Environment.GetEnvironmentVariable("MOVIEROLL_DECODE_OUT")
            ?? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(Environment.GetEnvironmentVariable("MOVIEROLL_LATENTS")!))!, "decoded");
        Directory.CreateDirectory(outDirectory);

        HunyuanVideo15VaeConfig config = HunyuanVideo15VaeConfig.Default;
        using HunyuanVideo15Vae vae = new(config);
        vae.LoadWeights(weights.GetAllTensors());
        using Tensor latents = file.GetTensor("latents");
        Assert.Equal(5, latents.Shape.Rank);
        using Tensor unscaled = new(latents.Shape, DType.F32);
        backend.Scale(unscaled, latents, 1f / config.ScalingFactor);
        // The pipeline's chunk unless MOVIEROLL_DECODE_CHUNK names one (latent frames per chunk): the decode on its own, at another chunk size.
        int chunk = int.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_DECODE_CHUNK"), out int named) && named > 0
            ? named : vae.ChunkFramesFor((int)latents.Shape[3], (int)latents.Shape[4], MovieRollPipeline.DecodeActivationBytes);
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        using Tensor rgb = vae.Decode(backend, unscaled, chunk);
        backend.Sync();
        output.WriteLine($"DECODE latents {latents.Shape} in chunks of {chunk} latent frames: {clock.Elapsed.TotalSeconds:F1} s, frames {rgb.Shape}");

        byte[][] frames = VideoRgbFrames.ExtractAllFrames(rgb);
        int width = (int)rgb.Shape[4], height = (int)rgb.Shape[3];
        Assert.Equal(4 * (latents.Shape[2] - 1) + 1, frames.Length);
        for (int i = 0; i < frames.Length; i++)
            File.WriteAllBytes(Path.Combine(outDirectory, $"frame-{i + 1:D4}.png"), PngEncoder.Encode(frames[i], width, height));
        output.WriteLine($"DECODE wrote {frames.Length} frames {width}x{height} to {outDirectory}");
    }
}
