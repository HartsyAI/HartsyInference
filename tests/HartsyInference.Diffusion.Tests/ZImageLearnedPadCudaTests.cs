using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The learned pad route (Z-Image Turbo and Base) on CUDA, on the seeded tiny Z-Image DiT: padded slots take the learned
/// <c>cap_pad_token</c> / <c>x_pad_token</c> and are attended like real tokens. Checks the CUDA output is finite and within a
/// bound of the CPU output. Runs only on a device; reported as skipped otherwise.</summary>
/// <remarks>Acceptance, written before the first CUDA run: relative L2 ≤ 1e-2 and max abs ≤ 2e-2 against the CPU output of the same
/// weights and inputs (F32 activations; CUDA GEMMs round through TF32/BF16 operands). The real Turbo weights are not used here.</remarks>
[Trait("Category", "GpuIntegration")]
public sealed class ZImageLearnedPadCudaTests
{
    [CudaDeviceFact]
    public void LearnedPad_OnCuda_MatchesCpuAndStaysFinite()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        Dictionary<string, Tensor> weights = ZImageTinyFixture.Weights(seed: 7);
        // 8×8 latent: 16 image tokens (padded to 32); 40 caption tokens (padded to 64). Both pads are real on the learned route.
        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 11);
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 40, ZImageTinyFixture.CapFeat), seed: 13);

        using ZImageTransformer onCpu = new(ZImageTinyFixture.Config() with { PadStrategy = ZImagePadStrategy.Learned });
        onCpu.LoadWeights(weights);
        using ZImageTransformer onGpu = new(ZImageTinyFixture.Config() with { PadStrategy = ZImagePadStrategy.Learned });
        onGpu.LoadWeights(ZImageTinyFixture.Weights(seed: 7));

        float[] reference = onCpu.Forward(cpu, latent, caption, sigma: 0.5f).AsSpan<float>().ToArray();
        ReadOnlySpan<float> gpu = onGpu.Forward(cuda, latent, caption, sigma: 0.5f).AsSpan<float>();

        Assert.True(gpu.ToArray().All(float.IsFinite), "The CUDA output holds a non-finite value.");
        double num = 0, den = 0;
        float maxAbs = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            float d = gpu[i] - reference[i];
            maxAbs = Math.Max(maxAbs, MathF.Abs(d));
            num += (double)d * d;
            den += (double)reference[i] * reference[i];
        }
        double relL2 = Math.Sqrt(num / den);
        Assert.True(relL2 <= 1e-2 && maxAbs <= 2e-2f, $"Learned pad CUDA vs CPU: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
    }
}
