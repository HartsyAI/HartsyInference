using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using static HartsyInference.Diffusion.Tests.MingImageFixture;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny Ming-Image DiT on CUDA: ZeroMasked padding with the −∞ key bias, against the fixture reference and against the
/// CPU backend. Runs only on a device; reported as skipped otherwise.
/// <para>Coverage limits: the fixture head dim is 16, below cuDNN's minimum of 32, so these tests do not reach cuDNN. The F16 route
/// tests assert the attention rows that ran (<see cref="AssertF16RowsRan"/>); the F32 tests do not. Vulkan has no coverage in this file.
/// The F16 cases run through <c>ForwardPacked</c>, where the non-base activation dtype (<c>DitDtype.Act</c>) applies; the F32 classic
/// <c>Forward</c> is only the F32 route.</para></summary>
/// <remarks>Acceptance, written before the first CUDA run. F32 token stream: relative L2 ≤ 1e-2 and max abs ≤ 2e-2 against the
/// fixture (CUDA GEMMs round through TF32/BF16 operands, so the bound is looser than the CPU test's 1e-3). F16 stream (the non-base
/// activation dtype): relative L2 ≤ 5e-2 and max abs ≤ 1e-1. Every output must be finite; a −∞ key bias that leaked into a softmax
/// as NaN would fail here before any bound is read.</remarks>
[Trait("Category", "GpuIntegration")]
[Collection("AttentionEvidence")]
public sealed class MingImageDitCudaTests
{
    private const double F32RelL2 = 1e-2;
    private const float F32MaxAbs = 2e-2f;
    private const double F16RelL2 = 5e-2;
    private const float F16MaxAbs = 1e-1f;

    /// <summary>The only rows the F16 route may execute at head dim 16. The token-major call (<c>ForwardPacked</c>, non-base) has
    /// <c>permute.dense</c> as its only admitting row: INT8 v2, flash and cuDNN gate head dim 128, 256 and 32 and refuse it. That row
    /// runs the head-major dense planner on the permuted operands, which admits the F16 narrowing row <c>materialized.f16</c>
    /// (observed on GPU, 4090, commit 157bf9fed: executed [materialized.f16, permute.dense]).</summary>
    private static readonly string[] F16Rows = ["permute.dense", "materialized.f16"];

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

    /// <summary>ZeroMasked with head dim 32 (cuDNN's minimum), on seeded weights with image and caption pads. It exercises the −∞
    /// bias at a head dim cuDNN accepts. Which attention row runs is not asserted; the test checks finite output and agreement
    /// with the CPU backend.</summary>
    [CudaDeviceFact]
    public void ZeroMasked_HeadDim32_OnCuda_MatchesCpuAndStaysFinite()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        ZImageConfig config = ZImageTinyFixture.Config(headDim: 32) with { PadStrategy = ZImagePadStrategy.ZeroMasked };
        // 8×8 latent: 16 image tokens (padded to 32); 40 caption tokens (padded to 64). Both pads are masked on this route.
        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 11);
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 40, ZImageTinyFixture.CapFeat), seed: 13);

        using ZImageTransformer onCpu = new(config);
        onCpu.LoadWeights(ZImageTinyFixture.Weights(seed: 7, headDim: 32));
        using ZImageTransformer onGpu = new(config);
        onGpu.LoadWeights(ZImageTinyFixture.Weights(seed: 7, headDim: 32));

        Tensor reference = onCpu.Forward(cpu, latent, caption, sigma: 0.5f);
        Tensor device = onGpu.Forward(cuda, latent, caption, sigma: 0.5f);
        Assert.True(device.AsSpan<float>().ToArray().All(float.IsFinite), "The CUDA output holds a non-finite value.");
        (float maxAbs, double relL2) = Compare(device, reference);
        Assert.True(relL2 <= F32RelL2 && maxAbs <= F32MaxAbs, $"Head dim 32 CUDA vs CPU: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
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

        // The F16 stream exists only in ForwardPacked (non-base); the F32 route runs the classic Forward. The F16 route records the
        // attention rows it executes, so the row is asserted rather than inferred.
        using AttentionEvidenceSession? evidence = isBase ? null : AttentionEvidence.Begin();
        Tensor onCuda = isBase
            ? transformer.Forward(cuda, latent, caption, sigma, captionExtra: extra)
            : transformer.UnpatchifyPacked(transformer.ForwardPacked(cuda, transformer.PatchifyLatent(cuda, latent), caption, sigma,
                hPacked: 4, wPacked: 6, captionExtra: extra), 16, 4, 6);
        if (evidence is not null) AssertF16RowsRan(evidence, l);
        Assert.True(onCuda.AsSpan<float>().ToArray().All(float.IsFinite), $"L={l}: the CUDA output holds a non-finite value.");
        (float maxAbs, double relL2) = Compare(onCuda, expected);
        // Printed on pass as well as fail, so a green run records its numbers (visible with the console logger).
        Console.WriteLine($"[MingImageDitCudaTests] L={l} isBase={isBase} CUDA vs fixture: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
        Assert.True(relL2 <= relBound && maxAbs <= maxBound, $"L={l} isBase={isBase} CUDA vs fixture: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");

        if (isBase)
        {
            Tensor onCpu = transformer.Forward(cpu, latent, caption, sigma, captionExtra: extra);
            (float cpuMax, double cpuRel) = Compare(onCuda, onCpu);
            Console.WriteLine($"[MingImageDitCudaTests] L={l} CUDA vs CPU: relL2 {cpuRel:E3}, maxAbs {cpuMax:E3}");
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

    /// <summary>Asserts the executed CUDA rows of an F16 route forward are exactly <see cref="F16Rows"/>: <c>permute.dense</c> (the token-major
    /// row) and <c>materialized.f16</c> (the head-major row it runs). A row outside that set, or a dropped event, fails with the rows
    /// that ran in the message.</summary>
    private static void AssertF16RowsRan(AttentionEvidenceSession evidence, int l)
    {
        string[] ran = evidence.Snapshot()
            .Where(e => e.Kind == AttentionEvidenceKind.Execution && e.Site == "cuda")
            .Select(e => e.Implementation ?? "(unnamed)")
            .Distinct()
            .OrderBy(r => r, StringComparer.Ordinal)
            .ToArray();
        string executed = string.Join(", ", ran);
        Assert.Equal(0L, evidence.Dropped);
        Assert.True(ran.Length > 0 && ran.All(r => F16Rows.Contains(r)) && F16Rows.All(r => ran.Contains(r)),
            $"L={l}: the F16 route must execute exactly [{string.Join(", ", F16Rows.OrderBy(r => r, StringComparer.Ordinal))}]; executed: [{executed}].");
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
