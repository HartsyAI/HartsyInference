using System.Diagnostics;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The real FLUX.2 VAE decoder (F32 convolutions) with the cuDNN F32 convolution route off and on: one 1024 x 1024 decode of a fixed latent, tiled at 64, timed warm, and
/// the two images compared by the largest difference in 8-bit levels and in the float tensor. Skips unless HARTSY_FLUX2_VAE names the file and a CUDA device opens; it prints, and
/// asserts only that the two decodes stay within a few levels of each other.</summary>
public sealed class VaeDecodeConvRouteGpuTests(ITestOutputHelper output)
{
    [Flux2VaeRouteFact]
    [Trait("Category", "GpuIntegration")]
    public void Flux2VaeDecode_CudnnF32ConvRoute_MatchesIm2col()
    {
        string vaePath = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE")!;
        Tensor latent = SeedGenerator.CreateNoise(new TensorShape(1, 32, 128, 128), 7);
        try
        {
            byte[][] rgb = new byte[2][];
            float[][] values = new float[2][];
            for (int arm = 0; arm < 2; arm++)
            {
                bool route = arm == 1;
                bool? previous = KnobStore.HasOverride(EngineKnobs.ConvCudnnF32) ? EngineKnobs.ConvCudnnF32.Value : null;
                KnobStore.Set(EngineKnobs.ConvCudnnF32, route);
                try
                {
                    using CudaBackend backend = new(0, PtxDirectory());
                    using Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "fibo2");
                    using (vae.Decoder.DecodeTiled(backend, latent, 64, 8)) { }   // the first decode uploads and plans
                    backend.Sync();
                    List<double> times = [];
                    Tensor image = null!;
                    for (int i = 0; i < 3; i++)
                    {
                        image?.Dispose();
                        Stopwatch clock = Stopwatch.StartNew();
                        image = vae.Decoder.DecodeTiled(backend, latent, 64, 8);
                        backend.Sync();
                        times.Add(clock.Elapsed.TotalMilliseconds);
                    }

                    rgb[arm] = ImagePostProcessor.TensorToRgbBytes(image);
                    values[arm] = image.AsReadOnlySpan<float>().ToArray();
                    image.Dispose();
                    CudnnConvPlanStats stats = backend.CudnnConvPlanStats;
                    output.WriteLine($"VAE {(route ? "cudnn-f32-conv" : "im2col")}: warm decode {times.Min():F0} ms min, {times.Order().ElementAt(1):F0} ms median; "
                        + $"cuDNN convs executed {stats.Executions}, plans built {stats.PlanBuilds} ({stats.BuildMs:F0} ms), engaged {backend.CudnnConvEngaged}");
                }
                finally
                {
                    if (previous is { } p) KnobStore.Set(EngineKnobs.ConvCudnnF32, p);
                    else KnobStore.Clear(EngineKnobs.ConvCudnnF32);
                }
            }

            int worst = 0;
            for (int i = 0; i < rgb[0].Length; i++) worst = Math.Max(worst, Math.Abs(rgb[0][i] - rgb[1][i]));
            double maxAbs = 0, sum = 0, sumRef = 0;
            for (int i = 0; i < values[0].Length; i++)
            {
                double d = Math.Abs(values[0][i] - values[1][i]);
                maxAbs = Math.Max(maxAbs, d);
                sum += d * d;
                sumRef += (double)values[0][i] * values[0][i];
            }

            output.WriteLine($"VAE decode, cudnn route vs im2col: max {worst} level(s) of 255, max float difference {maxAbs:E2}, relRMS {Math.Sqrt(sum / Math.Max(sumRef, 1e-30)):E2}");
            Assert.True(worst <= 3, $"the two routes differ by {worst} levels");
        }
        finally
        {
            latent.Dispose();
        }
    }

    private static string PtxDirectory()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate)) return candidate;
        }

        throw new DirectoryNotFoundException("HartsyInference.Cuda/Ptx was not found above the test binary.");
    }

    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
    private sealed class Flux2VaeRouteFactAttribute : FactAttribute
    {
        public Flux2VaeRouteFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE");
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = "SKIPPED: HARTSY_FLUX2_VAE is unset or not an existing file; the decode comparison did not run.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}); the decode comparison did not run.";
        }
    }
}
