using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Tensors that must outlive <see cref="IBackend.FreeActivations()"/>. The sweep drops device copies without reading them back, so one
/// whose only copy is on the device reads as zeros afterwards. A CPU run cannot show that.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class ActivationSweepGpuTests
{
    /// <summary><c>WanS2VPipeline</c> encodes the audio once and sweeps after every step, so both outputs have to survive a sweep.</summary>
    [CudaDeviceFact]
    public void WanS2VAudioFeatures_SurviveTheStepSweep()
    {
        const int layers = 3, audioDim = 8, dim = 16, frames = 8;
        Random rng = new(21);
        Dictionary<string, Tensor> weights = AudioEncoderWeights(rng, layers, audioDim, dim);
        WanS2VAudioEncoder encoder = new(layers, audioDim, dim);
        encoder.LoadWeights(weights);
        using Tensor features = IrisZTestData.Random(rng, frames, layers, audioDim);
        using CpuBackend cpu = new();
        (Tensor expectedGlobal, Tensor expectedLocal) = encoder.Forward(cpu, features);
        using CudaBackend cuda = GpuDevices.OpenCuda();
        (Tensor global, Tensor local) = encoder.Forward(cuda, features);
        try
        {
            cuda.FreeActivations();
            AssertClose(expectedGlobal, global);
            AssertClose(expectedLocal, local);
        }
        finally
        {
            foreach (Tensor tensor in new[] { expectedGlobal, expectedLocal, global, local }.Concat(weights.Values)) tensor.Dispose();
        }
    }

    /// <summary>A failed full-resolution decode reclaims the device before it tiles. A tensor the caller still holds is not the decoder's to drop.</summary>
    [CudaDeviceFact]
    public void AFailedFullResolutionVaeDecode_KeepsTheCallersTensors()
    {
        IrisZTestData.VaeWeights weights = new();
        VaeDecoder decoder = new(IrisZTestData.Vae);
        decoder.LoadWeights(weights);
        int failures = 0;
        decoder.FullResFailureForTests = () => { failures++; return new InvalidOperationException("injected"); };
        using Tensor latent = IrisZTestData.Random(new Random(22), 1, IrisZTestData.LatentChannels, 16, 16);
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Tensor held = new(latent.Shape, DType.F32);
        cuda.AddScalar(held, latent, 1f);
        using Tensor image = decoder.DecodeTiled(cuda, latent, tileLatentSize: 8, overlapLatent: 2);
        Assert.True(failures == 1, "the full-resolution decode was not attempted, so nothing was tested; is 1.5 GB of video memory free?");
        float[] source = latent.AsReadOnlySpan<float>().ToArray(), kept = held.AsReadOnlySpan<float>().ToArray();
        Assert.All(source.Zip(kept), static pair => Assert.Equal(pair.First + 1f, pair.Second, 1e-5f));
    }

    private static void AssertClose(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        float[] e = expected.AsReadOnlySpan<float>().ToArray(), a = actual.AsReadOnlySpan<float>().ToArray();
        double size = Math.Sqrt(e.Sum(static v => (double)v * v)), off = Math.Sqrt(e.Zip(a, static (x, y) => ((double)x - y) * ((double)x - y)).Sum());
        Assert.True(size > 0);
        Assert.True(off < 0.01 * size, $"relative L2 {off / size:E3}");
    }

    private static Dictionary<string, Tensor> AudioEncoderWeights(Random rng, int layers, int audioDim, int dim)
    {
        const string p = "casual_audio_encoder";
        int quarter = dim / 4, half = dim / 2;
        return new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            [$"{p}.weights"] = IrisZTestData.Filled(1f, layers),
            [$"{p}.encoder.conv1_local.conv.weight"] = IrisZTestData.Random(rng, 4 * quarter, audioDim, 3),
            [$"{p}.encoder.conv1_global.conv.weight"] = IrisZTestData.Random(rng, quarter, audioDim, 3),
            [$"{p}.encoder.conv2.conv.weight"] = IrisZTestData.Random(rng, half, quarter, 3),
            [$"{p}.encoder.conv3.conv.weight"] = IrisZTestData.Random(rng, dim, half, 3),
            [$"{p}.encoder.final_linear.weight"] = IrisZTestData.Random(rng, dim, dim),
            [$"{p}.encoder.padding_tokens"] = IrisZTestData.Random(rng, 1, 1, 1, dim),
        };
    }
}
