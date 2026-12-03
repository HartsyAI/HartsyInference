using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The black level of the engine's FLUX.2 VAE decode. A 2026-12-03 comparison with diffusers on RMBG 3.0 found the engine's decoded background about 0.014 above
/// diffusers' float32 decode of the same latent (-0.986 against -1.000). This decodes a saved all-background latent crop on CUDA and on the CPU backend, and prints the mean of each
/// decode, to say whether the offset is the CUDA path or the algorithm. Skipped unless HARTSY_FLUX2_VAE names the real VAE and RMBG3_VAE_PROBE names a folder holding
/// <c>crop_latent.npy</c> (float32 [1, 32, 48, 64], the engine's final latent over background) — the files the diffusers comparison wrote.</summary>
public sealed class Fibo2VaeBlackLevelGpuTests(ITestOutputHelper output)
{
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
    public sealed class ProbeFactAttribute : FactAttribute
    {
        public ProbeFactAttribute()
        {
            string? vae = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE");
            string? dir = Environment.GetEnvironmentVariable("RMBG3_VAE_PROBE");
            if (string.IsNullOrWhiteSpace(vae) || !File.Exists(vae) || string.IsNullOrWhiteSpace(dir) || !File.Exists(Path.Combine(dir, "crop_latent.npy")))
                Skip = "SKIPPED: HARTSY_FLUX2_VAE or RMBG3_VAE_PROBE (with crop_latent.npy) is not set; the black-level probe did not run.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}); the black-level probe did not run.";
        }
    }

    [ProbeFact]
    [Trait("Category", "GpuIntegration")]
    public void BackgroundMean_CudaAndCpu()
    {
        string vaePath = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE")!;
        string probe = Path.Combine(Environment.GetEnvironmentVariable("RMBG3_VAE_PROBE")!, "crop_latent.npy");
        using Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "fibo2");
        using Tensor latent = SavedNoise.LoadFloat32Npy(probe, new TensorShape(1, 32, 48, 64));

        using CudaBackend cuda = new(0, PtxDirectory());
        output.WriteLine($"CUDA   : {Decode(cuda, vae, latent)}");
        using CpuBackend cpu = new();
        output.WriteLine($"CPU    : {Decode(cpu, vae, latent)}");

        // Does encoding with the same VAE object change what the decoder then returns (a shared or in-place weight)?
        Assert.NotNull(vae.Encoder);
        using Tensor pixels = SeedGenerator.CreateNoise(new TensorShape(1, 3, 384, 512), 3);
        using Tensor encoded = vae.Encoder!.Encode(cuda, pixels);
        output.WriteLine($"CUDA after an encode: {Decode(cuda, vae, latent)}");
    }

    /// <summary>The full 1152 x 864 engine latent through the production decode (tile 64, overlap 8) and through the single-pass attempt (tile 512), against diffusers' float32 decode of the
    /// same latent (<c>diffusers_f32_of_engine_latent.npy</c>, <c>[1, 3, 864, 1152]</c>, from <c>tools/rmbg3-parity/vae_floor.py --out</c>) and <c>full_latent.npy</c> (<c>[1, 32, 108, 144]</c>).</summary>
    [FullProbeFact]
    [Trait("Category", "GpuIntegration")]
    public void FullLatent_TiledAndSinglePassAgainstDiffusersFloat32()
    {
        string folder = Environment.GetEnvironmentVariable("RMBG3_VAE_PROBE")!;
        string vaePath = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE")!;
        using Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "fibo2");
        using Tensor latent = SavedNoise.LoadFloat32Npy(Path.Combine(folder, "full_latent.npy"), new TensorShape(1, 32, 108, 144));
        float[] reference = ReadFloat32Npy(Path.Combine(folder, "diffusers_f32_of_engine_latent.npy"));

        using CudaBackend cuda = new(0, PtxDirectory());
        foreach (int tile in new[] { 64, 512 })
        {
            using Tensor vaeLatent = Flux2LatentOps.UnnormalizePatchified(cuda, latent, vae.BnMean, vae.BnVar, 1e-4f, 2);
            using Tensor image = vae.Decoder.DecodeTiled(cuda, vaeLatent, tile, 8);
            ReadOnlySpan<float> v = image.AsReadOnlySpan<float>();
            Assert.Equal(reference.Length, v.Length);
            double bgSum = 0, bgDiff = 0, bgSq = 0, allSq = 0;
            long bg = 0;
            int plane = reference.Length / 3;
            for (int i = 0; i < plane; i++)
            {
                bool background = reference[i] < -0.9f && reference[plane + i] < -0.9f && reference[2 * plane + i] < -0.9f;
                for (int c = 0; c < 3; c++)
                {
                    double d = v[c * plane + i] - reference[c * plane + i];
                    allSq += d * d;
                    if (background) { bgSum += v[c * plane + i]; bgDiff += d; bgSq += d * d; }
                }
                if (background) bg++;
            }
            output.WriteLine($"tile {tile}: background {bg * 100.0 / plane:F1} % of pixels, engine mean {bgSum / (3 * bg):F5}, engine minus diffusers float32: mean {bgDiff / (3 * bg):+0.00000;-0.00000}, rms {Math.Sqrt(bgSq / (3 * bg)):F5}; whole picture rms {Math.Sqrt(allSq / reference.Length):F5}");
        }
    }

    /// <summary>The decode a Fibo 2.0 edit asks for when the VRAM policy keeps the denoiser on the device. With most of the card taken (a device-only ballast stands in for the
    /// denoiser) the one-pass decode is blocked by memory and the decoder reports it; once the ballast is freed it is not blocked and the decode matches diffusers' float32
    /// decode of the same latent. The bounds come from that comparison (measured RMS 0.0006, mean offset 0.0005 on the whole picture), taken at about three and four times
    /// the measurement, not from the tiled decode's error (+0.014 mean).</summary>
    [FullProbeFact]
    [Trait("Category", "GpuIntegration")]
    public void OnePassDecode_AfterTheBallastIsFreed_MatchesDiffusersFloat32()
    {
        string folder = Environment.GetEnvironmentVariable("RMBG3_VAE_PROBE")!;
        string vaePath = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE")!;
        using Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "fibo2");
        using Tensor latent = SavedNoise.LoadFloat32Npy(Path.Combine(folder, "full_latent.npy"), new TensorShape(1, 32, 108, 144));
        float[] reference = ReadFloat32Npy(Path.Combine(folder, "diffusers_f32_of_engine_latent.npy"));
        using CudaBackend cuda = new(0, PtxDirectory());

        cuda.TrimMemoryPool();
        long ballastBytes = cuda.FreeMemoryBytes() - (2L << 30);
        Assert.True(ballastBytes > (1L << 30), "the card has too little free memory to stage the ballast");
        // A device-only allocation (the driver allocator, no host copy): a host tensor of this size would cost as much host memory as the card has free.
        ulong ballast = CudaMemory.AllocatePersistent((nuint)ballastBytes);
        try
        {
            Assert.True(vae.Decoder.FullResolutionBlockedByMemory(cuda, 1, 108, 144), "with the card nearly full the one-pass decode should be blocked by memory");
        }
        finally
        {
            CudaMemory.Free(ballast);
        }
        cuda.TrimMemoryPool();
        Assert.False(vae.Decoder.FullResolutionBlockedByMemory(cuda, 1, 108, 144), "with the ballast freed nothing should block the one-pass decode");

        using Tensor vaeLatent = Flux2LatentOps.UnnormalizePatchified(cuda, latent, vae.BnMean, vae.BnVar, 1e-4f, 2);
        using Tensor image = vae.Decoder.DecodeTiled(cuda, vaeLatent);
        ReadOnlySpan<float> v = image.AsReadOnlySpan<float>();
        int plane = reference.Length / 3;
        double sumSq = 0, bgDiff = 0;
        long bg = 0;
        for (int i = 0; i < plane; i++)
        {
            bool background = reference[i] < -0.9f && reference[plane + i] < -0.9f && reference[2 * plane + i] < -0.9f;
            for (int c = 0; c < 3; c++)
            {
                double d = v[c * plane + i] - reference[c * plane + i];
                sumSq += d * d;
                if (background) bgDiff += d;
            }
            if (background) bg++;
        }
        double rms = Math.Sqrt(sumSq / reference.Length), bgMean = bgDiff / (3 * bg);
        output.WriteLine($"one-pass decode against diffusers float32: whole-picture rms {rms:F5}, background mean offset {bgMean:+0.00000;-0.00000}");
        Assert.True(rms < 0.002, $"whole-picture rms {rms:F5} against diffusers' float32 decode");
        Assert.True(Math.Abs(bgMean) < 0.002, $"background mean offset {bgMean:F5} against diffusers' float32 decode");
    }

    private static float[] ReadFloat32Npy(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int header = 10 + BitConverter.ToUInt16(bytes, 8);
        float[] values = new float[(bytes.Length - header) / 4];
        Buffer.BlockCopy(bytes, header, values, 0, values.Length * 4);
        return values;
    }

    /// <summary><see cref="ProbeFactAttribute"/> that also needs <c>full_latent.npy</c> and <c>diffusers_f32_of_engine_latent.npy</c> in the probe folder: skipped, not passed, without them.</summary>
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
    public sealed class FullProbeFactAttribute : FactAttribute
    {
        public FullProbeFactAttribute()
        {
            string? vae = Environment.GetEnvironmentVariable("HARTSY_FLUX2_VAE");
            string? dir = Environment.GetEnvironmentVariable("RMBG3_VAE_PROBE");
            if (string.IsNullOrWhiteSpace(vae) || !File.Exists(vae) || string.IsNullOrWhiteSpace(dir)
                || !File.Exists(Path.Combine(dir, "full_latent.npy")) || !File.Exists(Path.Combine(dir, "diffusers_f32_of_engine_latent.npy")))
                Skip = "SKIPPED: HARTSY_FLUX2_VAE, or RMBG3_VAE_PROBE with full_latent.npy and diffusers_f32_of_engine_latent.npy, is not set; the probe did not run.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}); the probe did not run.";
        }
    }

    private static unsafe string Decode(IBackend backend, Flux2VaeComponents vae, Tensor latent)
    {
        using Tensor vaeLatent = Flux2LatentOps.UnnormalizePatchified(backend, latent, vae.BnMean, vae.BnVar, 1e-4f, 2);
        using Tensor image = vae.Decoder.DecodeTiled(backend, vaeLatent, 64, 8);
        ReadOnlySpan<float> v = image.AsReadOnlySpan<float>();
        double sum = 0, min = double.MaxValue, max = double.MinValue;
        foreach (float x in v) { sum += x; min = Math.Min(min, x); max = Math.Max(max, x); }
        return $"shape {image.Shape}, mean {sum / v.Length:F5}, min {min:F4}, max {max:F4}";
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
}
