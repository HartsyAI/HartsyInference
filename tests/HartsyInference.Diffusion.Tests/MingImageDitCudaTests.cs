using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using static HartsyInference.Diffusion.Tests.MingImageFixture;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny Ming-Image DiT on CUDA: ZeroMasked padding with the −∞ key bias on the cuDNN/generic attention rows, against the
/// fixture reference and against the CPU backend. Runs only on a device; reported as skipped otherwise.</summary>
/// <remarks>Acceptance, written before the first CUDA run. F32 token stream: relative L2 ≤ 1e-2 and max abs ≤ 2e-2 against the
/// fixture (CUDA GEMMs round through TF32/BF16 operands, so the bound is looser than the CPU test's 1e-3). F16 stream (the non-base
/// activation dtype): relative L2 ≤ 5e-2 and max abs ≤ 1e-1. Every output must be finite; a −∞ key bias that leaked into a softmax
/// as NaN would fail here before any bound is read.</remarks>
[Trait("Category", "GpuIntegration")]
public sealed class MingImageDitCudaTests
{
    private const double F32RelL2 = 1e-2;
    private const float F32MaxAbs = 2e-2f;
    private const double F16RelL2 = 5e-2;
    private const float F16MaxAbs = 1e-1f;

    [CudaDeviceFact]
    public void F32_L20_MatchesFixtureAndCpu() => AssertFixture(20, true, F32RelL2, F32MaxAbs);

    [CudaDeviceFact]
    public void F32_L32_MatchesFixtureAndCpu() => AssertFixture(32, true, F32RelL2, F32MaxAbs);

    [CudaDeviceFact]
    public void F16Route_L20_MatchesFixture() => AssertFixture(20, false, F16RelL2, F16MaxAbs);

    [CudaDeviceFact]
    public void F16Route_L32_MatchesFixture() => AssertFixture(32, false, F16RelL2, F16MaxAbs);

    /// <summary>Pad contents must not reach a valid token on CUDA either: the same forward with scribbled pads matches the clean one.</summary>
    [CudaDeviceFact]
    public void F32_PadContents_CannotChangeAValidTokenOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using SafeTensorsLoader loader = new();
        loader.Load(Path("dit.safetensors"));
        Dictionary<string, Tensor> weights = EngineWeights(loader);

        float sigma = Npy("dit_t.npy").AsSpan<float>()[0];
        Tensor latent = Latent(20), caption = Caption(20), extra = Extra(20);

        using ZImageTransformer clean = new(Config(isBase: true));
        clean.LoadWeights(weights);
        Tensor cleanOut = clean.Forward(cuda, latent, caption, sigma, captionExtra: extra);
        float[] reference = cleanOut.AsSpan<float>().ToArray();

        using ZImageTransformer scribbled = new(Config(isBase: true)) { PadFillHook = ZImageTinyFixture.ScribblePad };
        scribbled.LoadWeights(EngineWeights(loader));
        Tensor scribbledOut = scribbled.Forward(cuda, Latent(20), Caption(20), sigma, captionExtra: Extra(20));

        Assert.True(reference.All(float.IsFinite), "The clean CUDA output holds a non-finite value.");
        float maxAbs = MaxAbs(scribbledOut.AsSpan<float>(), reference);
        Assert.True(maxAbs <= 1e-5f, $"Pad contents changed a valid token on CUDA: max abs {maxAbs:E3}.");
    }

    private static void AssertFixture(int l, bool isBase, double relBound, float maxBound)
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        loader.Load(Path("dit.safetensors"));
        using ZImageTransformer transformer = new(Config(isBase));
        transformer.LoadWeights(EngineWeights(loader));

        Tensor expected = Npy($"dit_L{l}_out.npy");
        float sigma = Npy("dit_t.npy").AsSpan<float>()[0];
        Tensor latent = Latent(l), caption = Caption(l), extra = Extra(l);

        Tensor onCuda = transformer.Forward(cuda, latent, caption, sigma, captionExtra: extra);
        Assert.True(onCuda.AsSpan<float>().ToArray().All(float.IsFinite), $"L={l}: the CUDA output holds a non-finite value.");
        (float maxAbs, double relL2) = Compare(onCuda, expected);
        Assert.True(relL2 <= relBound && maxAbs <= maxBound, $"L={l} isBase={isBase} CUDA vs fixture: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");

        if (isBase)
        {
            Tensor onCpu = transformer.Forward(cpu, latent, caption, sigma, captionExtra: extra);
            (float cpuMax, double cpuRel) = Compare(onCuda, onCpu);
            Assert.True(cpuRel <= relBound && cpuMax <= maxBound, $"L={l} CUDA vs CPU: relL2 {cpuRel:E3}, maxAbs {cpuMax:E3}");
        }
    }

    private static Tensor Latent(int l)
    {
        Tensor x = Npy($"dit_L{l}_x.npy");   // [16, 1, 8, 12]
        Tensor latent = new(new TensorShape(1, 16, 8, 12), DType.F32);
        x.AsSpan<float>().CopyTo(latent.AsSpan<float>());
        return latent;
    }

    private static Tensor Caption(int l)
    {
        Tensor cap = Npy($"dit_L{l}_cap_feats.npy");
        Tensor caption = new(new TensorShape(1, 256, 48), DType.F32);
        cap.AsSpan<float>().CopyTo(caption.AsSpan<float>());
        return caption;
    }

    private static float MaxAbs(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(b.Length, a.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    private static Tensor Extra(int l)
    {
        Tensor cap2 = Npy($"dit_L{l}_cap_feats_2.npy");
        Tensor extra = new(new TensorShape(1, l, 64), DType.F32);
        cap2.AsSpan<float>().CopyTo(extra.AsSpan<float>());
        return extra;
    }
}
