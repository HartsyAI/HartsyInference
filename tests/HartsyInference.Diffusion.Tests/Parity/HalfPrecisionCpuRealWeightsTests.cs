using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Models whose published weights are 16-bit and reach the CPU kernels as stored, against diffusers in F32 on the same values
/// (<c>dump_half_precision_cpu.py</c>). Environment: <c>HALF_SD15</c> the fp16 SD 1.5 checkpoint, <c>HALF_FLUX2_VAE</c> a BF16 FLUX.2 VAE
/// in diffusers layout, <c>HALF_REF</c> the dump, <c>HALF_WAN21_VAE</c> the BF16 Wan 2.1 VAE. Skipped when one is unset.</summary>
public sealed class HalfPrecisionCpuRealWeightsTests(ITestOutputHelper output)
{
    // Fixed before the first run: both sides compute in F32 from the same values, so only the order of the sums differs.
    // The SD 1.5 UNet failed it at 3.0e-4 against diffusers as released: the engine's UNet uses the tanh GELU on every backend where
    // diffusers uses the exact one (diffusers with the tanh form is 3.0e-4 from itself). The dump's unet.out uses the tanh form.
    private const double Bound = 1e-4;

    [RealWeightsFact("HALF_SD15", "HALF_REF")]
    public void TheSd15UNetMatchesTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        using CheckpointSource source = CheckpointSource.Open(Environment.GetEnvironmentVariable("HALF_SD15")!);
        UNet unet = new(UNetConfig.Sd15);
        unet.LoadWeights(Sd15CheckpointConverter.Convert(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal)).UNet);
        Compare("SD 1.5 UNet", reference, "unet", backend => unet.Forward(backend, reference.GetTensor("unet.latent"), 481, reference.GetTensor("unet.text")));
    }

    [RealWeightsFact("HALF_SD15", "HALF_REF")]
    public void TheSd15VaeMatchesTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        using CheckpointSource source = CheckpointSource.Open(Environment.GetEnvironmentVariable("HALF_SD15")!);
        VaeDecoder decoder = new(VaeConfig.Sd15);
        decoder.LoadWeights(Sd15CheckpointConverter.Convert(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal)).Vae);
        Compare("SD 1.5 VAE", reference, "vae", backend => decoder.DecodeTiled(backend, reference.GetTensor("vae.latent")));
    }

    [RealWeightsFact("HALF_FLUX2_VAE", "HALF_REF")]
    public void TheFlux2VaeMatchesTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        using SafeTensorsLoader source = new();
        source.Load(Environment.GetEnvironmentVariable("HALF_FLUX2_VAE")!);
        VaeDecoder decoder = new(VaeConfig.Flux2);
        decoder.LoadWeights(source.GetAllTensors());
        Compare("FLUX.2 VAE", reference, "flux2", backend => decoder.DecodeTiled(backend, reference.GetTensor("flux2.latent")));
    }

    /// <summary>The released Wan 2.1 VAE is a BF16 file and the VAE classes bind it as stored. Both halves must give what its F32 copy gives.</summary>
    [RealWeightsFact("HALF_WAN21_VAE")]
    public void TheWan21VaeTakesItsStoredWeights()
    {
        (Dictionary<string, Tensor> stored, CheckpointSource source) = LanceCheckpointConverter.LoadVae(Environment.GetEnvironmentVariable("HALF_WAN21_VAE")!);
        List<IDisposable> owned = [source];
        Dictionary<string, Tensor> widened = TensorCasts.EnsureF32(stored, owned);
        Assert.NotEmpty(owned.OfType<Tensor>());
        using CpuBackend backend = new();
        using Tensor clip = new(new TensorShape([1L, 3, 1, 64, 64]), DType.F32);
        Span<float> pixels = clip.AsSpan<float>();
        for (int i = 0; i < pixels.Length; i++) pixels[i] = MathF.Sin(i * 0.013f) * 0.8f;

        Assert.Equal(RoundTrip(widened), RoundTrip(stored));
        owned.Reverse();
        foreach (IDisposable item in owned) item.Dispose();

        float[] RoundTrip(Dictionary<string, Tensor> weights)
        {
            Wan21VaeEncoder encoder = new();
            encoder.LoadWeights(weights);
            Wan21VaeDecoder decoder = new();
            decoder.LoadWeights(weights);
            using Tensor latent = encoder.Encode(backend, clip);
            using Tensor decoded = decoder.Decode(backend, latent);
            return [.. latent.AsReadOnlySpan<float>(), .. decoded.AsReadOnlySpan<float>()];
        }
    }

    private static SafeTensorsLoader Reference()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable("HALF_REF")!);
        return loader;
    }

    private void Compare(string name, SafeTensorsLoader reference, string key, Func<IBackend, Tensor> run)
    {
        using CpuBackend backend = new();
        double error = 0;
        for (int call = 1; call <= 2; call++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            using Tensor actual = run(backend);
            double seconds = clock.Elapsed.TotalSeconds;
            error = RelativeRms(reference.GetTensor($"{key}.out").AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>());
            output.WriteLine($"{name} call {call}: relative RMS {error:E2} against diffusers, {seconds:F2} s");
        }
        Assert.True(error < Bound, $"{name}: relative RMS {error:E2}, bound {Bound:E0}");
    }

    private static double RelativeRms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, power = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = (double)actual[i] - expected[i];
            error += d * d;
            power += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(error / power);
    }
}
