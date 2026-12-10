using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Ideogram 4.6 dev variant, its size rules and the edit snapback. Needs no weights.</summary>
public sealed class Ideogram46RecipeTests
{
    private static readonly string[] SharedKeys = ["embed_image_indicator.weight", "llm_cond_proj.weight", "layers.0.attention.qkv.weight"];
    private readonly Ideogram4Recipe _recipe = new();

    /// <summary>The prompt's token ids against the released tokenizer (<c>tests/python-reference/dump_ideogram46_tokens.py</c>): plain and JSON prompts,
    /// text-to-image and edits, which leave out the assistant turn.</summary>
    [Fact]
    public void PromptTokensMatchTheReleasedTokenizer()
    {
        using Qwen3Tokenizer tokenizer = new(Ideogram4Config.V46.MaxTextTokens);
        Ideogram4RecipePipeline pipeline = new(null!, tokenizer, null!, null!, null, []);
        MethodInfo encode = typeof(Ideogram4RecipePipeline).GetMethod("EncodePrompt", BindingFlags.NonPublic | BindingFlags.Instance)!;
        MethodInfo trim = typeof(Ideogram4RecipePipeline).GetMethod("WithoutAssistantTurn", BindingFlags.NonPublic | BindingFlags.Instance)!;
        using JsonDocument cases = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ideogram46", "tokens.json")));
        foreach (JsonElement item in cases.RootElement.EnumerateArray())
        {
            (WeightedTokenSequence prompt, _) =
                ((WeightedTokenSequence, RegionalPlan?))encode.Invoke(pipeline, [item.GetProperty("prompt").GetString()!, 1024, 1024, 12])!;
            if (item.GetProperty("edit").GetBoolean()) prompt = (WeightedTokenSequence)trim.Invoke(pipeline, [prompt])!;
            Assert.Equal(item.GetProperty("ids").EnumerateArray().Select(id => id.GetInt32()), prompt.Tokens);
        }
    }

    /// <summary>CFG and a negative prompt are ignored with a line each in the log; neither is refused.</summary>
    [Fact]
    public void GuidanceSettingsAreIgnoredAndNamed()
    {
        ImageRequest plain = new() { Prompt = "a fox" };
        Assert.Empty(Ideogram46Request.Ignored(plain));
        Assert.Empty(Ideogram46Request.Ignored(plain with { CfgScale = 1f, NegativePrompt = " " }));
        IReadOnlyList<string> notes = Ideogram46Request.Ignored(plain with { CfgScale = 4.5f, NegativePrompt = "blurry" });
        Assert.Collection(notes, cfg => Assert.StartsWith("CFG 4.5 is ignored", cfg), negative => Assert.StartsWith("Negative prompt is ignored", negative));
    }

    [Fact]
    public void RegionsWithReferencesAreRefusedBeforeAnythingIsEncoded()
    {
        const string regional = "a street <region:0,0,0.5,1> a red car";
        Ideogram46Request.RequireNoRegionsWithReferences(regional, references: 0);
        Ideogram46Request.RequireNoRegionsWithReferences("a street", references: 2);
        Assert.Throws<NotSupportedException>(() => Ideogram46Request.RequireNoRegionsWithReferences(regional, references: 1));
    }

    [Theory]
    [InlineData("")]
    [InlineData("model.diffusion_model.")]
    public void TheWeightsPickTheVariantOverAnyHint(string prefix)
    {
        CheckpointProbe four = Probe(SharedKeys.Select(key => prefix + key));
        CheckpointProbe fourSix = Probe(SharedKeys.Append("ref_latent_proj.weight").Select(key => prefix + key));
        Assert.True(ModelVariantResolver.Classify(Ideogram4Variants.Catalog, four, ["ideogram4.6-dev"]).Is(Ideogram4Variants.V4));
        // SwarmUI classes a 4.6 file as ideogram-4, so this is the hint it sends.
        Assert.True(ModelVariantResolver.Classify(Ideogram4Variants.Catalog, fourSix, ["ideogram-4"]).Is(Ideogram4Variants.V46));
        Assert.True(ModelVariantResolver.Classify(Ideogram4Variants.Catalog, CheckpointProbe.Empty, ["ideogram4.6-dev"]).Is(Ideogram4Variants.V46));
        Assert.True(ModelVariantResolver.Classify(Ideogram4Variants.Catalog, CheckpointProbe.Empty, []).Is(Ideogram4Variants.V4));
    }

    [Fact]
    public void TheVariantCarriesItsOwnContract()
    {
        ResolvedModelVariant variant = new("ideogram4", Ideogram4Variants.V46, ModelVariantSource.Structure, "test");
        Assert.Equal((12, 1f), (_recipe.DefaultsFor(variant).Steps, _recipe.DefaultsFor(variant).CfgScale));
        Assert.Equal(ImageFeatures.RefEdit, _recipe.SupportsFor(variant) & (ImageFeatures.RefEdit | ImageFeatures.Img2Img | ImageFeatures.Inpaint));
        Assert.False(_recipe.InputLimitsFor(variant).ReferencesRequireInitImage);
        Assert.Empty(_recipe.PromptFor(variant)!.Problems());

        Assert.Equal((20, 7f), (_recipe.DefaultsFor(null).Steps, _recipe.DefaultsFor(null).CfgScale));
        Assert.Equal(_recipe.Supports, _recipe.SupportsFor(null));
        Assert.Same(_recipe.Prompt, _recipe.PromptFor(null));
    }

    [Fact]
    public void TheCatalogEntryNamesTheGatedFileAndNoUnconditionalTransformer()
    {
        CatalogEntry entry = ModelCatalog.Find(Ideogram4Variants.CatalogId)!;
        Assert.True(_recipe.Matches(entry.Id));
        Assert.Equal("ideogram-ai/Ideogram-4.6-dev-Comfy", entry.Assets[0].Repo);
        Assert.Contains("gated", entry.Assets[0].Role);
        Assert.Contains(SideModels.Qwen3VL_8B_QwenImage21, entry.Assets);
        Assert.DoesNotContain(SideModels.Ideogram4Unconditional, entry.Assets);
    }

    [Fact]
    public void ReferencesSnapToTheReferencesSizes()
    {
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ideogram46", "meta.json")));
        int cases = 0;
        foreach (JsonProperty size in meta.RootElement.GetProperty("snapped_sizes").EnumerateObject())
        {
            int[] from = [.. size.Name.Split('x').Select(int.Parse)];
            Assert.Equal((size.Value[0].GetInt32(), size.Value[1].GetInt32()), Ideogram46Request.ReferenceSize(from[0], from[1]));
            cases++;
        }
        Assert.Equal(6, cases);
    }

    [Fact]
    public void AnEditIsGeneratedOnItsSourcesGridAndOtherSizesOnTheOutputGrid()
    {
        ImageData source = Solid(1000, 750, 10);
        Assert.Equal((992, 736), Ideogram46Request.OutputSize(1000, 750, source));
        Assert.Equal((1008, 752), Ideogram46Request.OutputSize(1010, 760, source));
        Assert.Equal((4096, 4096), Ideogram46Request.OutputSize(4096, 4096, null));
        Assert.Throws<ArgumentException>(() => Ideogram46Request.OutputSize(4112, 4096, null));
        Assert.Throws<ArgumentException>(() => Ideogram46Request.OutputSize(2048, 256, null));
        Assert.Throws<ArgumentException>(() => Ideogram46Request.ToVaeInputs([Solid(200, 200, 0)]));
        Assert.Contains("32768 tokens", Assert.Throws<ArgumentException>(
            () => Ideogram46Request.ToVaeInputs([Solid(4096, 4096, 0), Solid(4096, 4096, 0)])).Message);
    }

    [Fact]
    public void SnapbackKeepsTheEditAndRestoresTheRest()
    {
        const int size = 400;
        ImageData source = Pattern(size, size, drift: 0);
        ImageData edited = Pattern(size, size, drift: 4);
        for (int y = 40; y < 100; y++)
            for (int x = 40; x < 100; x++) (edited.Rgb[(y * size + x) * 3], edited.Rgb[(y * size + x) * 3 + 1], edited.Rgb[(y * size + x) * 3 + 2]) = (230, 20, 30);

        ImageData result = EditSnapback.Apply(edited, source);

        // Past the feather from the edited square every byte is the source's; inside it the edit stays red.
        for (int y = 0; y < size; y++)
            for (int x = y < 200 ? 200 : 0; x < size; x++)
                Assert.Equal(source.Rgb[(y * size + x) * 3 + 1], result.Rgb[(y * size + x) * 3 + 1]);
        int centre = (70 * size + 70) * 3;
        Assert.InRange(result.Rgb[centre], 215, 240);
        Assert.InRange(result.Rgb[centre + 1], 0, 40);
    }

    [Fact]
    public void SnapbackReturnsTheSourceWhenNothingChangedEnough()
    {
        ImageData source = Pattern(160, 120, drift: 0);
        Assert.Equal(source.Rgb, EditSnapback.Apply(Pattern(160, 120, drift: 6), source).Rgb);
        Assert.Throws<ArgumentException>(() => EditSnapback.Apply(Pattern(160, 128, drift: 0), source));
    }

    [Fact]
    public void TheChamferDistanceUsesOpenCvsFiveByFiveSteps()
    {
        bool[] set = new bool[21 * 21];
        set[10 * 21 + 10] = true;
        float[] distance = EditSnapback.ChamferDistance(set, 21, 21);
        Assert.Equal(0f, distance[10 * 21 + 10]);
        Assert.Equal(7f, distance[10 * 21 + 17], 4);
        Assert.Equal(1.4f, distance[11 * 21 + 11], 3);
        Assert.Equal(2.1969f, distance[8 * 21 + 11], 3);
        Assert.Equal(distance, distance.Reverse());
        Assert.All(EditSnapback.ChamferDistance(new bool[25], 5, 5), d => Assert.True(d > 1000f));
    }

    [Fact]
    public void TheDiscDilationHasTheEllipticElementsShape()
    {
        const int radius = 3, size = 11;
        bool[] set = new bool[size * size];
        set[5 * size + 5] = true;
        bool[] dilated = EditSnapback.DilateByDisc(set, size, size, radius);
        // round(sqrt(9 - dy²)) for dy = 0..3: 3, 3, 2, 0.
        int[] widths = [.. Enumerable.Range(0, size).Select(y => dilated.AsSpan(y * size, size).Count(true))];
        Assert.Equal([0, 0, 1, 5, 7, 7, 7, 5, 1, 0, 0], widths);
    }

    private static CheckpointProbe Probe(IEnumerable<string> keys) => CheckpointProbe.Empty with { Keys = keys.ToHashSet(StringComparer.Ordinal) };

    private static ImageData Solid(int width, int height, byte level)
    {
        byte[] rgb = new byte[width * height * 3];
        Array.Fill(rgb, level);
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>A soft gradient, uniformly shifted by <paramref name="drift"/> levels (the small drift an edit leaves everywhere).</summary>
    private static ImageData Pattern(int width, int height, int drift)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < width * height; i++)
        {
            rgb[i * 3] = (byte)(60 + i % width * 60 / width + drift);
            rgb[i * 3 + 1] = (byte)(80 + i / width * 60 / height + drift);
            rgb[i * 3 + 2] = (byte)(100 + drift);
        }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }
}
