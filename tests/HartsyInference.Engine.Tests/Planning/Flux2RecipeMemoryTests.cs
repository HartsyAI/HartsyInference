using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Flux2Memory;

/// <summary>What the FLUX.2 recipe declares about memory, per variant, and that the memory planner reads that declaration: only the Klein 9B
/// and Open Vision Banana builds place their DiT through the streaming scope, so only they may be planned as streamable.</summary>
public sealed class Flux2RecipeMemoryTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "flux2-memory-" + Guid.NewGuid().ToString("N"));
    // The planned activations depend on the block dtype knob; pinned here so the plan and the expected value read the same one whatever
    // another test does to the process-wide store meanwhile.
    private readonly IDisposable _knobs = KnobProfile.Create("flux2-memory").With(EngineKnobs.DitF16, true).Push();

    public Flux2RecipeMemoryTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        _knobs.Dispose();
        Directory.Delete(_dir, recursive: true);
    }

    [Theory]
    [InlineData("open-vision-banana-4b", MemoryCapabilities.BlockStreaming)]
    [InlineData("open-vision-banana-9b", MemoryCapabilities.BlockStreaming)]
    [InlineData("klein-4b", MemoryCapabilities.None)]
    [InlineData("klein-9b", MemoryCapabilities.BlockStreaming)]
    [InlineData("klein-base-9b", MemoryCapabilities.BlockStreaming)]
    [InlineData("dev", MemoryCapabilities.None)]
    public void OnlyTheEditPipelineBuildsDeclareBlockStreaming(string variant, MemoryCapabilities expected)
    {
        IArchitectureRecipe recipe = new Flux2Recipe();

        Assert.Equal(expected, recipe.MemorySupportsFor(Variant(variant)));
        // The family-level answer covers the pipelines that preload the whole DiT.
        Assert.Equal(MemoryCapabilities.None, recipe.MemorySupports);
        Assert.Equal(MemoryCapabilities.None, recipe.MemorySupportsFor(null));
    }

    [Fact]
    public void ThePlannerReadsTheVariantsDeclarationAndThePipelinesActivationFormula()
    {
        string path = WriteTinyFp32Transformer(out long storedBytes);
        MemoryEstimateRequest request = new(1024, 1024);

        MemoryEstimate banana = CheckpointMemoryProfile.For(Spec(path, "flux2:open-vision-banana-4b")).Estimate(request, _ => true);
        MemoryPhase denoise = banana.Phases.Single(phase => phase.Component == MemoryComponent.Denoiser);
        Assert.True(denoise.Streamable, "the planner must see the Open Vision Banana build as streamable");
        // The FP32 release is held at F16, and a streamed plan needs less than the resident one.
        Assert.Equal(storedBytes / 2, denoise.WeightBytes);
        Assert.True(denoise.StreamFloorWeightBytes < denoise.WeightBytes);
        // The prompt and two 64x64 grids (the target and the photo), by the formula the pipeline hands its block placement.
        Assert.Equal(Flux2EditPipeline.ActivationReserveBytes(Flux2EditRecipePipeline.PromptTokens, 2 * 64 * 64, Flux2Config.Klein4B,
                EngineKnobs.DitF16.Value),
            denoise.ActivationBytes);
        Assert.Equal(MemoryEstimateAccuracy.Recipe, banana.Accuracy);

        MemoryEstimate klein = CheckpointMemoryProfile.For(Spec(path, "flux2:klein-4b")).Estimate(request, _ => true);
        MemoryPhase kleinDenoise = klein.Phases.Single(phase => phase.Component == MemoryComponent.Denoiser);
        Assert.False(kleinDenoise.Streamable, "the plain FLUX.2 pipeline preloads the whole DiT");
        Assert.Equal(storedBytes, kleinDenoise.WeightBytes);
        Assert.Equal(MemoryEstimateAccuracy.HeaderOnly, klein.Accuracy);
    }

    [Fact]
    public void ThePlannedActivationsFollowTheSizeThePipelineRunsAt()
    {
        string path = WriteTinyFp32Transformer(out _);
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(Spec(path, "flux2:open-vision-banana-9b"));

        // Above one megapixel the photo is scaled to that area, so a larger request plans the same grids.
        long capped = Activation(profile, 2048, 2048);
        Assert.Equal(Activation(profile, 1024, 1024), capped);
        Assert.Equal(Flux2EditPipeline.ActivationReserveBytes(Flux2EditRecipePipeline.PromptTokens, 2 * 64 * 64, Flux2Config.Klein9B,
            EngineKnobs.DitF16.Value), capped);
        Assert.True(Activation(profile, 512, 512) < capped);
    }

    /// <summary>Klein's text-to-image runs one grid at the size asked for, uncapped, where a reference edit runs two at a capped size: the plan
    /// holds whichever is larger.</summary>
    [Theory]
    [InlineData(1024, 1024, 2 * 64 * 64)]
    [InlineData(2048, 2048, 128 * 128)]
    public void KleinNineBPlansTheLargerOfAnEditAndAnUncappedGeneration(int width, int height, long imageTokens)
    {
        string path = WriteTinyFp32Transformer(out _);
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(Spec(path, "flux2:klein-9b"));

        Assert.Equal(Flux2EditPipeline.ActivationReserveBytes(Flux2EditRecipePipeline.PromptTokens, imageTokens, Flux2Config.Klein9B,
            EngineKnobs.DitF16.Value), Activation(profile, width, height));
    }

    /// <summary>The activation reserve against what the denoise loop was measured to hold beside its weights on an RTX 3060 12 GB
    /// (1024x768, one reference, 512 prompt tokens, F16 blocks, 28 steps; device memory sampled through the loop, minus the idle card and the weights
    /// the placement reported). The 4B figure is from a fully resident run, so the weights are exact. The 9B streamed, and what its window
    /// held at the peak was not measured: the 2,496 MiB subtracted for it is an assumption, that the peak fell where the window was widest
    /// (two double blocks and two single ones). With a narrower window at the peak the true figure would be larger. The reserve must cover the measurement with a
    /// quarter to spare and stay under twice it, so a change to the formula's constants is checked against the card, not against itself.</summary>
    [Theory]
    [InlineData(false, 1045)] // 9,640 MiB loop peak - 1,203 idle - 7,020 blocks - 372 shared
    [InlineData(true, 1444)] // 10,777 MiB loop peak - 1,169 idle - 676 shared - 4,992 prefix - 2,496 window (assumed, not measured)
    public void TheActivationReserveCoversTheMeasuredLoopWithAMargin(bool nineB, long measuredMiB)
    {
        const long promptTokens = 512, gridTokens = 64 * 48;
        long reserve = Flux2EditPipeline.ActivationReserveBytes(promptTokens, 2 * gridTokens, nineB ? Flux2Config.Klein9B : Flux2Config.Klein4B,
            f16Blocks: true);
        long measured = measuredMiB << 20;

        Assert.True(reserve >= measured + measured / 4, $"reserve {reserve >> 20} MiB leaves less than 25% over the measured {measuredMiB} MiB");
        Assert.True(reserve <= 2 * measured, $"reserve {reserve >> 20} MiB is more than twice the measured {measuredMiB} MiB");
    }

    private static long Activation(CheckpointMemoryProfile profile, int width, int height) =>
        profile.Estimate(new MemoryEstimateRequest(width, height), _ => true).Phases
            .Single(phase => phase.Component == MemoryComponent.Denoiser).ActivationBytes;

    private static ResolvedModelVariant Variant(string id) =>
        ModelVariantResolver.Resolve(Flux2Variants.Catalog, new ModelVariantEvidence(null, [id]));

    private static ModelSpec Spec(string path, string requested) =>
        new() { Requested = requested, Modality = Modality.Image, LocalPath = path };

    /// <summary>An FP32 file with FLUX.2's diffusers block names: two double blocks, six single blocks and one shared tensor.</summary>
    private string WriteTinyFp32Transformer(out long storedBytes)
    {
        string path = Path.Combine(_dir, "transformer.safetensors");
        string[] names =
        [
            "x_embedder.weight",
            "transformer_blocks.0.attn.to_q.weight", "transformer_blocks.1.attn.to_q.weight",
            .. Enumerable.Range(0, 6).Select(block => $"single_transformer_blocks.{block}.attn.to_out.weight"),
        ];
        Dictionary<string, Tensor> tensors = [];
        try
        {
            foreach (string name in names)
                tensors[name] = new Tensor(new TensorShape(8, 8), DType.F32);
            SafeTensorsWriter.Save(path, tensors);
            storedBytes = names.Length * 8L * 8 * sizeof(float);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
        return path;
    }
}
