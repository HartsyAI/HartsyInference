using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Parity of the LongCat-Image DiT, its CFG renorm and its sigma schedule against diffusers. The fixture is written by
/// <c>tests/python-reference/dump_longcat_image_tiny.py</c> (versions in <c>Fixtures/longcat_image_tiny/meta.json</c>): a random tiny
/// <c>FluxTransformer2DModel</c> with its pooled branch zeroed, fed LongCat's position ids, saved under LongCat's key names. diffusers
/// 0.35.1 has no LongCat class, so this checks our engine against diffusers' Flux blocks and RoPE under LongCat's ids; LongCat's own
/// class was read and matches Flux block for block (see the dump script's header). F32 CPU on both sides.</summary>
public sealed class LongCatImageParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "longcat_image_tiny");

    // Relative RMS against diffusers, F32 on both sides; the bound is a few times the measured value (see the test output).
    // The sigma-0.6 forward sits about 15x above the float floor, and all of it is the timestep sinusoid: its phase reaches 600 rad, where
    // torch's float32 exp and ours round a frequency an ulp apart (the FLUX.2 parity tests document the same gap). The same weights at sigma
    // 0.001 (phase under 1 rad) agree to the floor, which is what the second bound pins. diffusers float32 is 4.3e-7 from its own float64.
    private const double ForwardTolerance = 5e-5;
    private const double FloorTolerance = 5e-6;

    private static float Sigma => Meta("sigma");

    private static float LowSigma => Meta("low_sigma");

    private static int TextLen => (int)Meta("text_len");

    private static float Meta(string name) => JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json"))).RootElement.GetProperty(name).GetSingle();

    private static FluxConfig Tiny => new()
    {
        HiddenSize = 32, NumHeads = 2, HeadDim = 16, Depth = 2, DepthSingleBlocks = 3, InChannels = 16, OutChannels = 16,
        ContextInDim = 24, VecInDim = 0, AxesDim = [4, 6, 6], PooledVector = false, GuidanceEmbed = false, TextPositionAxes = [1, 2], TimeEmbedKeyPrefix = "time_embed",
        PositionIds = FluxPositionIdLayout.LongCat, AllowF16Loop = false,
    };

    [Fact]
    public void TheForwardMatchesDiffusers()
    {
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Load("weights.safetensors");
        using SafeTensorsLoader reference = Load("reference.safetensors");
        FluxTransformer transformer = new(Tiny);
        transformer.LoadWeights(weights.GetAllTensors());
        using Tensor noise = reference.GetTensor("noise");
        using Tensor cond = reference.GetTensor("cond");
        using Tensor expected = reference.GetTensor("velocity");

        using Tensor velocity = transformer.Forward(backend, noise, cond, Sigma, clipPooled: null, guidanceScale: 0f, txtSeqLen: TextLen, hPacked: 2, wPacked: 3);
        AssertRelRms("text-to-image velocity", velocity, expected, ForwardTolerance);
    }

    [Fact]
    public void TheForwardAtASmallSigmaMatchesDiffusersAtTheFloat32Floor()
    {
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Load("weights.safetensors");
        using SafeTensorsLoader reference = Load("reference.safetensors");
        FluxTransformer transformer = new(Tiny);
        transformer.LoadWeights(weights.GetAllTensors());
        using Tensor noise = reference.GetTensor("noise");
        using Tensor cond = reference.GetTensor("cond");
        using Tensor expected = reference.GetTensor("velocity_low");

        using Tensor velocity = transformer.Forward(backend, noise, cond, LowSigma, clipPooled: null, guidanceScale: 0f, txtSeqLen: TextLen, hPacked: 2, wPacked: 3);
        AssertRelRms("small-sigma velocity", velocity, expected, FloorTolerance);
    }

    [Fact]
    public void TheForwardWithAReferenceMatchesDiffusers()
    {
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = Load("weights.safetensors");
        using SafeTensorsLoader reference = Load("reference.safetensors");
        FluxTransformer transformer = new(Tiny);
        transformer.LoadWeights(weights.GetAllTensors());
        using Tensor noise = reference.GetTensor("noise");
        using Tensor refTokens = reference.GetTensor("ref_tokens");
        using Tensor cond = reference.GetTensor("cond");
        using Tensor expected = reference.GetTensor("velocity_ref");
        using Tensor both = new(new TensorShape(1, 12, 16), DType.F32);
        backend.Concat(both, [noise, refTokens], 1);

        using Tensor velocity = transformer.Forward(backend, both, cond, Sigma, clipPooled: null, guidanceScale: 0f, txtSeqLen: TextLen, hPacked: 2, wPacked: 3,
            attnBias: null, refSeqLen: 6, refHPacked: 2, refWPacked: 3);
        AssertRelRms("target + reference velocity", velocity, expected, ForwardTolerance);
    }

    [Fact]
    public void ThePositionIdsAreLongCats()
    {
        using SafeTensorsLoader reference = Load("reference.safetensors");
        using Tensor txt = reference.GetTensor("txt_ids");
        using Tensor img = reference.GetTensor("img_ids");
        using Tensor refIds = reference.GetTensor("ref_ids");
        using Tensor ours = FluxRope.BuildPositionIdsLongCat(txtSeqLen: TextLen, hPacked: 2, wPacked: 3, refHPacked: 2, refWPacked: 3);

        ReadOnlySpan<float> o = ours.AsReadOnlySpan<float>();
        float[] expected = [.. txt.AsReadOnlySpan<float>(), .. img.AsReadOnlySpan<float>(), .. refIds.AsReadOnlySpan<float>()];
        Assert.Equal(expected.Length, o.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], o[i]);
        }
    }

    [Fact]
    public void TheCfgRenormMatchesTheDiffusersPipeline()
    {
        using SafeTensorsLoader reference = Load("reference.safetensors");
        using Tensor cond = reference.GetTensor("cfg_cond");
        using Tensor uncond = reference.GetTensor("cfg_uncond");
        using Tensor expected = reference.GetTensor("cfg_renorm");
        using Tensor plain = reference.GetTensor("cfg_plain");

        using Tensor renormed = CfgHelper.ApplyCfgNormalized(uncond, cond, 4.0f, eps: 1e-8f, ratioMin: 0f, ratioMax: 1f);
        AssertRelRms("renormed guidance", renormed, expected, 1e-6);
        using Tensor unclamped = CfgHelper.ApplyCfg(uncond, cond, 4.0f);
        AssertRelRms("plain guidance", unclamped, plain, 1e-6);
    }

    [Theory]
    [InlineData("base", 6)]
    [InlineData("base", 1024)]
    [InlineData("base", 4096)]
    [InlineData("turbo", 6)]
    [InlineData("turbo", 1024)]
    [InlineData("turbo", 4096)]
    public void TheSigmaScheduleMatchesDiffusers(string build, int tokens)
    {
        using SafeTensorsLoader reference = Load("reference.safetensors");
        using Tensor sigmas = reference.GetTensor($"sigmas_{build}_{tokens}");
        using Tensor timesteps = reference.GetTensor($"timesteps_{build}_{tokens}");
        (double baseShift, double maxShift) = build == "base" ? (0.5, 1.15) : (1.15, 1.15);

        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(
            FlowMatchEulerDiscreteScheduler.DynamicShiftMu(tokens, baseShift: baseShift, maxShift: maxShift));
        scheduler.SetTimesteps(5);

        float[] ours = scheduler.Sigmas();
        ReadOnlySpan<float> expected = sigmas.AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, ours.Length);
        for (int i = 0; i < ours.Length; i++)
        {
            Assert.True(Math.Abs(ours[i] - expected[i]) <= 1e-6f, $"{build}/{tokens} sigma[{i}]: {ours[i]} vs {expected[i]}");
        }
        ReadOnlySpan<float> expectedTimesteps = timesteps.AsReadOnlySpan<float>();
        for (int i = 0; i < expectedTimesteps.Length; i++)
        {
            Assert.True(Math.Abs(scheduler.Timesteps[i] - expectedTimesteps[i]) <= 1e-3f, $"{build}/{tokens} timestep[{i}]");
        }
    }

    private static SafeTensorsLoader Load(string file)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, file));
        return loader;
    }

    private static void AssertRelRms(string what, Tensor actual, Tensor expected, double tolerance)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        double sum = 0, err = 0;
        for (int i = 0; i < e.Length; i++)
        {
            sum += (double)e[i] * e[i];
            err += (double)(a[i] - e[i]) * (a[i] - e[i]);
        }
        double rel = Math.Sqrt(err / Math.Max(sum, 1e-30));
        Assert.True(rel <= tolerance, $"{what}: relative RMS {rel:E2} against diffusers exceeds {tolerance:E0}");
        Console.WriteLine($"{what}: relative RMS {rel:E2}");
    }
}
