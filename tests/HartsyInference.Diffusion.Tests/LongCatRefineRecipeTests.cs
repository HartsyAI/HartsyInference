using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The base LongCat recipes with the 720p refinement (<c>numerics.longcatRefine</c>) end to end on a tiny checkpoint and
/// tiny LoRAs written to disk, umT5 and the VAE stood in. The values are not meaningful: the tests check the path, the clip it
/// returns, what the VAE is asked to encode, and the refusals. A 16x16 generation refines at the square bucket, 960x960.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class LongCatRefineRecipeTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void ARefinedGenerationReturnsTwiceTheFramesAt720p(bool distilled, bool image)
    {
        using Release release = new(refinementLora: true, cfgStepLora: distilled);

        (VideoGenerationResult plain, _, List<float[]> plainDecoded) = release.Generate(distilled, image, refine: false);
        (VideoGenerationResult refined, List<int> encoded, List<float[]> decoded) = release.Generate(distilled, image, refine: true);

        Assert.Equal(5, plain.Frames.Count);
        // Five frames doubled, at the bucket for a square source, written at twice the rate.
        Assert.Equal(10, refined.Frames.Count);
        Assert.All(refined.Frames, static frame => Assert.Equal((960, 960), (frame.Width, frame.Height)));
        Assert.Equal(16, refined.Fps);
        // The refinement encodes the padded clip, then the condition: an image is padded to 13 frames, and the clip to 29.
        Assert.Equal(image ? new[] { 1, 29, 13 } : [13], encoded);
        // The generation itself is untouched by the refinement LoRA being attached: its latents are those of a run without it.
        Assert.Equal(plainDecoded[0], decoded[0]);
        Assert.Equal(2, decoded.Count);
        Assert.All(decoded[1], static value => Assert.True(float.IsFinite(value)));
    }

    /// <summary>The released LoRAs are gigabytes: the recipe attaches their factors as views of the files, and the parts dispose in
    /// the loaders' order.</summary>
    [Fact]
    public void TheRecipesLorasAreAttachedWithoutASecondHostCopy()
    {
        using Release release = new(refinementLora: true, cfgStepLora: true);
        using LongCatRecipeStandIns standIns = new(LongCatTestData.Tiny.CaptionChannels, LongCatTestData.Tiny.InChannels);
        using CpuBackend backend = new();
        List<IDisposable> loaders = [];
        try
        {
            LongCatParts parts = LongCatRecipeSupport.LoadParts(release.Context(backend), loaders, standIns.Sides, attachCfgStep: true,
                attachRefinement: true);

            LowRankAdjunctTerm[] terms = [.. parts.Dit.EnumerateWeights()
                .Where(static w => w.LowRankAdjunct is not null)
                .SelectMany(static w => w.LowRankAdjunct!.Terms)];

            Assert.NotEmpty(terms);
            Assert.All(terms, static term => Assert.False(term.Down.OwnsMemory || term.Up!.OwnsMemory));
        }
        finally
        {
            foreach (IDisposable loader in loaders)
                loader.Dispose();
        }
    }

    [Fact]
    public void ARefinementWithoutItsLoraIsRefusedAtConstruction()
    {
        using Release release = new(refinementLora: false, cfgStepLora: false);

        NotSupportedException refused = Assert.Throws<NotSupportedException>(
            () => release.Generate(distilled: false, image: false, refine: true));

        Assert.Contains("refinement_lora.safetensors", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void APipelineBuiltWithTheRefinementRefusesAContinuationWhateverTheKnobSaysNow()
    {
        using Release release = new(refinementLora: true, cfgStepLora: false);
        using LongCatRecipeStandIns standIns = new(LongCatTestData.Tiny.CaptionChannels, LongCatTestData.Tiny.InChannels);
        using CpuBackend backend = new();
        IVideoRecipePipeline built;
        using (KnobProfile.Create("longcat-refine").With(EngineKnobs.LongCatRefine, true).Push())
            built = new LongCatVideoRecipe(standIns.Sides).Construct(release.Context(backend));
        using IVideoRecipePipeline pipeline = built;
        VideoRequest request = new() { Prompt = "x" };
        VideoEffectiveSettings settings = new()
        {
            Width = 16, Height = 16, Frames = 17, Fps = 15, Steps = 2, CfgScale = 1f, Seed = 3,
            ReferenceSizing = VideoReferenceSizing.Native, LockedFields = default,
        };
        LongCatContinuation.Source source = new([], [], 16, 16, 16, 16);

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => ((LongCatVideoRecipePipeline)pipeline)
            .GenerateFrom(request, settings, source, progress: null, CancellationToken.None));

        Assert.Contains("numerics.longcatRefine", refused.Message, StringComparison.Ordinal);
        Assert.Empty(standIns.Vae.EncodedClipFrames);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PlanningRefusesToRefineAContinuation(bool refine)
    {
        VideoRequest request = new() { Prompt = "x", VideoContinuation = new VideoClip { Data = [1], Format = "mp4" } };
        VideoEffectiveSettings settings = new()
        {
            Width = 832, Height = 480, Frames = 93, Fps = 15, Steps = 50, CfgScale = 4f, Seed = 1,
            ReferenceSizing = VideoReferenceSizing.Native, LockedFields = default,
        };
        using IDisposable scope = KnobProfile.Create("longcat-refine").With(EngineKnobs.LongCatRefine, refine).Push();

        string? refusal = new LongCatVideoRecipe().RequestRefusal(request, settings);

        Assert.Equal(refine, refusal?.Contains("numerics.longcatRefine", StringComparison.Ordinal) == true);
    }

    /// <summary>A tiny base release in <c>dit/</c> with its LoRAs in <c>lora/</c>, the layout the recipes read.</summary>
    private sealed class Release : IDisposable
    {
        private readonly string _root = Path.Combine(Path.GetTempPath(), "longcat-refine-" + Guid.NewGuid().ToString("N"));

        public Release(bool refinementLora, bool cfgStepLora)
        {
            string dit = Path.Combine(_root, "dit"), lora = Path.Combine(_root, "lora");
            Directory.CreateDirectory(dit);
            Directory.CreateDirectory(lora);
            Dictionary<string, Tensor> weights = LongCatTestData.Weights(LongCatTestData.Tiny, seed: 71);
            LongCatTestData.WriteCheckpoint(dit, weights);
            LongCatTestData.DisposeAll(weights);
            // One key block in 200 is read: the CPU run stays short at 960x960, and the path is the same.
            string config = Path.Combine(dit, "config.json");
            File.WriteAllText(config, File.ReadAllText(config).TrimEnd().TrimEnd('}') + ""","bsa_params":{"sparsity":0.995}}""");
            if (refinementLora)
                new LongCatLoraFixture(Path.Combine(lora, "refinement_lora.safetensors"), LongCatTestData.Tiny, 5).Dispose();
            if (cfgStepLora)
                new LongCatLoraFixture(Path.Combine(lora, "cfg_step_lora.safetensors"), LongCatTestData.Tiny, 9).Dispose();
        }

        public RecipeContext Context(CpuBackend backend) => new() { CheckpointPath = Path.Combine(_root, "dit"), Backend = backend };

        public (VideoGenerationResult Result, List<int> Encoded, List<float[]> Decoded) Generate(bool distilled, bool image, bool refine)
        {
            using LongCatRecipeStandIns standIns = new(LongCatTestData.Tiny.CaptionChannels, LongCatTestData.Tiny.InChannels);
            using IDisposable scope = KnobProfile.Create("longcat-refine").With(EngineKnobs.LongCatRefine, refine).Push();
            using CpuBackend backend = new();
            IVideoRecipe recipe = distilled ? new LongCatVideoDistilledRecipe(standIns.Sides) : new LongCatVideoRecipe(standIns.Sides);
            using IVideoRecipePipeline pipeline = recipe.Construct(Context(backend));
            byte[] rgb = Enumerable.Range(0, 16 * 16 * 3).Select(static i => (byte)(i % 251)).ToArray();
            VideoRequest request = new()
            {
                Prompt = "a lighthouse at dusk", NegativePrompt = "", Seed = 3,
                InitImage = image ? new ImageData { Rgb = rgb, Width = 16, Height = 16 } : null,
            };
            VideoEffectiveSettings settings = new()
            {
                Width = 16, Height = 16, Frames = 5, Fps = 8, Steps = 2, CfgScale = 1f, Seed = 3,
                ReferenceSizing = VideoReferenceSizing.Native, LockedFields = default,
            };
            VideoGenerationResult result = pipeline.Generate(request, settings, progress: null, CancellationToken.None);
            return (result, [.. standIns.Vae.EncodedClipFrames], [.. standIns.Vae.Decoded.Select(static d => d.Values)]);
        }

        public void Dispose() => Directory.Delete(_root, recursive: true);
    }
}
