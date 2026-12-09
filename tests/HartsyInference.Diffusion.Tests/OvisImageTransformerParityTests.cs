using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Parity of the Ovis-Image DiT (the Flux.1 blocks with gated MLPs, a text RMSNorm, no pooled vector and text ids on
/// RoPE axes 1 and 2) against the unmodified upstream diffusers <c>OvisImageTransformer2DModel</c>. The fixture holds random tiny
/// weights in the BFL / ComfyUI layout the real <c>ovis_image_bf16.safetensors</c> uses (BF16, so the reference ran on the exact
/// values the engine loads) and the reference velocity; regenerate with <c>tests/python-reference/dump_ovis_image_tiny.py</c>
/// (<c>Fixtures/ovis_image_tiny/meta.json</c> records the source file hash and versions). F32 CPU on both sides.
/// Synthetic weights only: this proves the block wiring and the key mapping, not the real checkpoint.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class OvisImageTransformerParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "ovis_image_tiny");

    private const int Hidden = 64, Heads = 2, HeadDim = 32, Doubles = 2, Singles = 2, InChannels = 16, ContextDim = 24;
    private const int TextLen = 5, GridH = 2, GridW = 3;

    // Relative RMS of the velocity against diffusers: 3.6e-7 measured on Windows x64 (the float32 floor; the timestep sinusoid
    // alone rounds a few ulp apart in exp), bound at about 5x. A wrong text position id, a swapped gate/up half or an
    // un-widened norm scale each moved it by 1e-2 or more while this was written.
    private const double ForwardTolerance = 2e-6;

    private static FluxConfig Tiny => FluxConfig.OvisImage with
    {
        HiddenSize = Hidden, NumHeads = Heads, HeadDim = HeadDim, Depth = Doubles, DepthSingleBlocks = Singles,
        InChannels = InChannels, OutChannels = InChannels, ContextInDim = ContextDim, AxesDim = [8, 12, 12],
    };

    [Fact]
    public void TheComfyLayoutIsSplitIntoTheCanonicalGatedNames()
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(Dir, "weights.safetensors"));
        FluxCheckpointConverter.ConvertedWeights converted = FluxCheckpointConverter.Convert(weights.GetAllTensors());

        Assert.Empty(converted.ClipL);
        Assert.Contains("context_embedder_norm.weight", converted.Transformer.Keys);
        Assert.Contains("transformer_blocks.0.ff.gate_proj.weight", converted.Transformer.Keys);
        Assert.Contains("transformer_blocks.1.ff_context.up_proj.bias", converted.Transformer.Keys);
        Assert.Contains("transformer_blocks.1.ff_context.down_proj.weight", converted.Transformer.Keys);
        Assert.Contains("single_transformer_blocks.1.proj_mlp_gate.weight", converted.Transformer.Keys);
        Assert.Contains("single_transformer_blocks.1.proj_mlp_up.bias", converted.Transformer.Keys);
        Assert.DoesNotContain("single_transformer_blocks.0.proj_mlp.weight", converted.Transformer.Keys);
        Assert.DoesNotContain(converted.Transformer.Keys, k => k.StartsWith("time_text_embed.text_embedder", StringComparison.Ordinal));
        Assert.Equal(new TensorShape(Hidden * 4, Hidden), converted.Transformer["single_transformer_blocks.0.proj_mlp_gate.weight"].Shape);
        Assert.Equal(new TensorShape(Hidden, Hidden), converted.Transformer["transformer_blocks.0.attn.add_k_proj.weight"].Shape);
        (int doubleBlocks, int singleBlocks, bool hasGuidance) = FluxCheckpointConverter.DetectArchitecture(converted.Transformer);
        Assert.Equal((Doubles, Singles, false), (doubleBlocks, singleBlocks, hasGuidance));
    }

    [Fact]
    public void TheForwardMatchesDiffusers()
    {
        using IDisposable f32 = KnobProfile.Create("ovis-parity").With(EngineKnobs.DitF16, false).Push();
        using CpuBackend backend = new();
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine(Dir, "weights.safetensors"));
        FluxCheckpointConverter.ConvertedWeights converted = FluxCheckpointConverter.Convert(weights.GetAllTensors());
        using FluxTransformer transformer = new(Tiny);
        transformer.LoadWeights(converted.Transformer);

        using SafeTensorsLoader inputs = new();
        inputs.Load(Path.Combine(Dir, "inputs.safetensors"));
        using SafeTensorsLoader expectedFile = new();
        expectedFile.Load(Path.Combine(Dir, "expected.safetensors"));
        using Tensor latents = inputs.GetTensor("latents");
        using Tensor context = inputs.GetTensor("context");
        using Tensor expected = expectedFile.GetTensor("velocity");

        using Tensor velocity = transformer.Forward(backend, latents, context, 0.6f, clipPooled: null, guidanceScale: 0f,
            txtSeqLen: TextLen, hPacked: GridH, wPacked: GridW);

        AssertRelRms("velocity", velocity, expected, ForwardTolerance);
    }

    [Fact]
    public void TextPositionAxesOutsideTheThreeRopeAxesAreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new FluxTransformer(Tiny with { TextPositionAxes = [1, 3] }));
    }

    [Fact]
    public void TheDiffusersFolderLayoutIsRefusedByName()
    {
        using Tensor norm = new(new TensorShape(ContextDim), DType.F32);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => FluxCheckpointConverter.Convert(
            new Dictionary<string, Tensor> { ["transformer_blocks.0.attn.to_q.weight"] = norm, ["context_embedder_norm.weight"] = norm }));
        Assert.Contains("BFL", error.Message);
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
    }
}
