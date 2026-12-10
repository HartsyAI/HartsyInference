using System.Diagnostics;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The Wan 2.1 VAE decoding in BF16 against its own F32 decode, on the released weights: set <c>HARTSY_WAN21_VAE</c> to
/// <c>wan_2.1_vae.safetensors</c>. The clip is a synthetic moving pattern, encoded by the same VAE.</summary>
[Trait("Category", "Integration")]
[Trait("Category", "GpuIntegration")]
public sealed class Wan21VaeDecodeDtypeTests(ITestOutputHelper output)
{
    private const int Frames = 9, Height = 480, Width = 848;

    [CudaRealWeightsFact("HARTSY_WAN21_VAE")]
    public void ABf16DecodeStaysCloseToTheF32One()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        (Dictionary<string, Tensor> stored, CheckpointSource source) =
            LanceCheckpointConverter.LoadVae(Environment.GetEnvironmentVariable("HARTSY_WAN21_VAE")!);
        using (source)
        {
            Dictionary<string, Tensor> weights = VaePrecisionHelper.CastVaeWeights(stored, DType.F32);   // as the engine loads it
            Wan21VaeEncoder encoder = new();
            encoder.LoadWeights(weights);
            using Tensor clip = Pattern();
            using Tensor latent = encoder.Encode(backend, clip);
            backend.Sync();
            backend.FreeWeights(encoder.EnumerateWeights());

            using Tensor bf16 = Decode(backend, weights, latent, DType.BF16);
            using Tensor f32 = Decode(backend, weights, latent, DType.F32);

            ReadOnlySpan<float> a = bf16.AsReadOnlySpan<float>(), b = f32.AsReadOnlySpan<float>();
            double error = 0;
            for (int i = 0; i < a.Length; i++)
            {
                double delta = Math.Clamp(a[i], -1f, 1f) - Math.Clamp(b[i], -1f, 1f);
                error += delta * delta;
            }
            double psnr = 10 * Math.Log10(4 / (error / a.Length));
            output.WriteLine($"BF16 against F32: {psnr:F1} dB");
            Assert.True(psnr >= 40, $"PSNR {psnr:F1} dB is under 40 dB.");
        }
    }

    private Tensor Decode(CudaBackend backend, Dictionary<string, Tensor> weights, Tensor latent, DType dtype)
    {
        Wan21VaeDecoder decoder = new(computeDtype: dtype);
        decoder.LoadWeights(weights);
        backend.FreeActivations();
        backend.TrimMemoryPool();
        long before = backend.FreeMemoryBytes(), lowest = before;
        using CancellationTokenSource stop = new();
        Task sampler = Task.Run(async () =>
        {
            while (!stop.IsCancellationRequested)
            {
                lowest = Math.Min(lowest, backend.GetVramInfo().FreeBytes);
                await Task.Delay(5);
            }
        });
        Stopwatch clock = Stopwatch.StartNew();
        backend.PreloadWeights(decoder.EnumerateWeights());
        Tensor rgb = decoder.Decode(backend, latent);
        backend.Sync();
        _ = rgb.AsReadOnlySpan<float>().Length;
        output.WriteLine($"{dtype}: {clock.Elapsed.TotalSeconds:F1} s for {Frames} frames, {(before - lowest) >> 20} MiB taken at the peak");
        stop.Cancel();
        sampler.Wait();
        backend.FreeWeights(decoder.EnumerateWeights());
        return rgb;
    }

    private static Tensor Pattern()
    {
        Tensor clip = new(new TensorShape([1L, 3, Frames, Height, Width]), DType.F32);
        Span<float> values = clip.AsSpan<float>();
        int at = 0;
        for (int c = 0; c < 3; c++)
            for (int t = 0; t < Frames; t++)
                for (int y = 0; y < Height; y++)
                    for (int x = 0; x < Width; x++)
                        values[at++] = 0.6f * MathF.Sin(x * 0.03f + t * 0.4f + c) * MathF.Cos(y * 0.05f - t * 0.2f) + ((x / 40 + y / 40) % 2 == 0 ? 0.2f : -0.2f);
        return clip;
    }
}
