using System.Globalization;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A region's text conditioning on CUDA. Recipes encode the regions first; encoding a base prompt that is not cached then sweeps the
/// device's activations, which drops a tensor whose only copy is there, and the region reads as zeros.</summary>
[Collection(GlobalKnobStore.Name)]
[Trait("Category", "GpuIntegration")]
public sealed class RegionalPromptGpuTests(ITestOutputHelper output)
{
    private const string ModelEnv = "HARTSY_REGION_MODEL", RootEnv = "HARTSY_REGION_MODELS_ROOT", OutEnv = "HARTSY_REGION_OUT";

    [CudaDeviceFact]
    public void ARegionsConditioning_SurvivesAnActivationSweep()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Tensor baseCond = new(new TensorShape(1), DType.F32);
        RegionalPlan? plan = RegionalPromptResolver.Resolve("a field <region:0,0,0.5,1>a barn", baseCond, 64, 64, 1, _ =>
        {
            using Tensor text = new(new TensorShape(1, 2, 4), DType.F32);
            text.AsSpan<float>().Fill(1.5f);
            Tensor encoded = new(text.Shape, DType.F32);
            cuda.AddScalar(encoded, text, 0.5f);
            return encoded;
        });
        Assert.NotNull(plan);
        try
        {
            cuda.FreeActivations();
            Assert.All(Assert.Single(plan.Regions).Cond.AsReadOnlySpan<float>().ToArray(), static value => Assert.Equal(2f, value));
        }
        finally
        {
            RegionalPromptResolver.DisposeRegions(plan);
        }
    }

    /// <summary>One regional request three times on one loaded model. The first encodes its base prompt, the others find it cached. The second and
    /// third agreeing shows the model repeats; the first must agree with them as closely. <c>HARTSY_REGION_MODEL</c> is a FLUX.1, FLUX.2 or Ideogram 4 checkpoint,
    /// with <c>HARTSY_REGION_FAMILY</c> (<c>flux1</c>, <c>flux2</c>, the default, or <c>ideogram4</c>), <c>HARTSY_REGION_STEPS</c> and
    /// <c>HARTSY_REGION_CFG</c>. The 512-pixel default (<c>HARTSY_REGION_SIZE</c>) is one VAE tile. At
    /// 768 FLUX.2 Klein 4B did not repeat even on a plain prompt: one run of three was 7 levels off in colour.
    /// <c>HARTSY_REGION_MODELS_ROOT</c> holds its encoders and VAE; <c>HARTSY_REGION_OUT</c> takes the images as PPM.</summary>
    [RegionModelFact]
    public void ARegionalRequest_IsTheSameWhetherItsBasePromptIsCached()
    {
        string family = Setting("HARTSY_REGION_FAMILY", "flux2");
        KnobProfile knobs = KnobProfile.Create("regional-prompt").With(EngineKnobs.SideModelAutofetch, false).With(EngineKnobs.AllowDownloads, false);
        if (Setting(RootEnv, "") is { Length: > 0 } root)
            knobs = knobs.With(EngineKnobs.ModelsRoot, root);
        using IDisposable pushed = knobs.Push();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        IArchitectureRecipe recipe = family switch
        {
            "flux1" => new Flux1Recipe(),
            "flux2" => new Flux2Recipe(),
            "ideogram4" => new Ideogram4Recipe(),
            _ => throw new ArgumentException($"Unknown family '{family}'."),
        };
        using IRecipePipeline pipeline = recipe.Construct(new RecipeContext { CheckpointPath = Environment.GetEnvironmentVariable(ModelEnv)!, Backend = cuda });
        ImageRequest request = new()
        {
            Prompt = Setting("HARTSY_REGION_PROMPT", "a wide photograph of a green meadow under a blue sky <region:0,0.2,0.5,0.8,1>a bright red "
                + "wooden barn <region:0.5,0.2,0.5,0.8,1>a large yellow school bus"),
            Seed = 7,
        };
        int size = int.Parse(Setting("HARTSY_REGION_SIZE", "512"), CultureInfo.InvariantCulture);
        ImageEffectiveSettings settings = new()
        {
            Width = size, Height = size, Steps = int.Parse(Setting("HARTSY_REGION_STEPS", "4"), CultureInfo.InvariantCulture),
            CfgScale = float.Parse(Setting("HARTSY_REGION_CFG", "1"), CultureInfo.InvariantCulture),
        };
        byte[][] images = new byte[3][];
        for (int i = 0; i < images.Length; i++)
        {
            ImageResult result = pipeline.Generate(request, settings, null, CancellationToken.None);
            images[i] = result.Rgb;
            if (Setting(OutEnv, "") is { Length: > 0 } folder)
                WritePpm(Path.Combine(folder, $"{family}_run{i + 1}.ppm"), result);
        }
        double uncached = MeanDifference(images[0], images[1]), repeat = MeanDifference(images[1], images[2]);
        output.WriteLine($"{family}: first against cached {uncached:F3} levels, cached against cached {repeat:F3} levels");
        // A lost region moves the picture by many levels; half a level leaves room for a kernel that does not repeat bit for bit.
        Assert.True(repeat < 0.5, $"the model does not repeat: {repeat:F3} levels between two cached runs");
        Assert.True(uncached < repeat + 0.5, $"the uncached run is {uncached:F3} levels from the cached one");
    }

    private static string Setting(string variable, string fallback) =>
        Environment.GetEnvironmentVariable(variable) is { Length: > 0 } value ? value : fallback;

    private static double MeanDifference(byte[] a, byte[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, static (x, y) => Math.Abs(x - y)).Average();
    }

    private static void WritePpm(string path, ImageResult image)
    {
        using FileStream file = File.Create(path);
        file.Write(System.Text.Encoding.ASCII.GetBytes($"P6\n{image.Width} {image.Height}\n255\n"));
        file.Write(image.Rgb);
    }

    private sealed class RegionModelFactAttribute : FactAttribute
    {
        public RegionModelFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable(ModelEnv);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = $"SKIPPED: {ModelEnv} is unset or not an existing file.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}
