using System.Reflection;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Whether the F16 sandwich damp that the resident INT8 route drops shows on real Z-Image Turbo INT8 weights: the latent of every
/// step in three lanes with one seed. F32 has no damp and is the reference; F16 is what ships; "F16, damp applied" folds the factor into the
/// row scales here, in the test, the way a fix would. Reports relative RMS against F32 and the count of non-finite values, and asserts nothing
/// about which is right.</summary>
[Trait("Category", "Integration")]
[Trait("Category", "GpuIntegration")]
public sealed class Int8DampRealWeightsMeasurement(ITestOutputHelper output)
{
    private const string Checkpoint = "HARTSY_ZIMAGE_INT8";
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    [RealWeightsFact(Checkpoint)]
    public void LatentsPerStep()
    {
        string[] prompts = ["a red fox standing in fresh snow at dawn, photograph", "a shop sign that reads OPEN LATE, neon, rainy street"];
        List<float[]>[] f32 = Run("f32", f16: false, applyDamp: false, prompts);
        List<float[]>[] f16 = Run("f16", f16: true, applyDamp: false, prompts);
        List<float[]>[] damped = Run("f16-damped", f16: true, applyDamp: true, prompts);
        for (int p = 0; p < prompts.Length; p++)
        {
            for (int step = 0; step < Math.Min(f32[p].Count, Math.Min(f16[p].Count, damped[p].Count)); step++)
            {
                output.WriteLine(FormattableString.Invariant(
                    $"prompt {p} step {step + 1}: F16 {Rel(f16[p][step], f32[p][step]):E3}, F16 damped {Rel(damped[p][step], f32[p][step]):E3}, ")
                    + $"non-finite {Bad(f32[p][step])}/{Bad(f16[p][step])}/{Bad(damped[p][step])}");
            }
        }
    }

    private List<float[]>[] Run(string lane, bool f16, bool applyDamp, string[] prompts)
    {
        using IDisposable knobs = KnobProfile.Create("int8-damp-" + lane).With(EngineKnobs.DitF16, f16)
            .With(EngineKnobs.ModelsRoot, Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS")).Push();
        using CudaBackend backend = GpuDevices.OpenCuda();
        using IRecipePipeline recipe = new ZImageRecipe().Construct(new RecipeContext
        {
            CheckpointPath = Environment.GetEnvironmentVariable(Checkpoint)!, Backend = backend,
        });
        ZImagePipeline pipeline = (ZImagePipeline)Field(recipe, "_pipeline");
        ZImageTransformer transformer = (ZImageTransformer)Field(pipeline, "_transformer");
        Tensor[] damped = [.. transformer.EnumerateWeights().Where(w => w.DType == DType.I8 && w.Fp8ScaleFactor != 1f)];
        output.WriteLine($"{lane}: {damped.Length} INT8 weights carry the damp factor");
        if (applyDamp)
        {
            foreach (Tensor weight in damped)
            {
                Tensor scale = weight.QuantInfo!.RowScale!.CastTo(DType.F32).To(weight.Device);
                foreach (ref float value in scale.AsSpan<float>()) value *= weight.Fp8ScaleFactor;
                weight.QuantInfo = new QuantWeightInfo
                {
                    Format = weight.QuantInfo.Format, RowScale = scale, ConvRotGroupSize = weight.QuantInfo.ConvRotGroupSize,
                    FullPrecisionMatMul = weight.QuantInfo.FullPrecisionMatMul,
                };
                weight.Fp8ScaleFactor = 1f;
            }
        }
        List<float[]>[] latents = new List<float[]>[prompts.Length];
        for (int p = 0; p < prompts.Length; p++)
        {
            ImageRequest request = new() { Prompt = prompts[p], Width = 512, Height = 512, Steps = 1, CfgScale = 1f, Seed = 42 };
            // One step through the recipe fills its prompt cache; the measured run then takes the embedding from there.
            Attempt(lane, "one-step run", () => recipe.Generate(request, ImageEffectiveSettings.Of(request), null, CancellationToken.None));
            Tensor caption = (Tensor)Field(recipe, "_cachedPositive");
            List<float[]> steps = latents[p] = [];
            TextToImageRequest inner = new() { Prompt = "", NegativePrompt = "", Width = 512, Height = 512, Steps = 8, CfgScale = 1f, Seed = 42 };
            int prompt = p;
            Attempt(lane, $"prompt {p}", () =>
            {
                (byte[] rgb, int width, int height, _) = pipeline.GenerateFromEmbeddings(caption, inner, onProgress: progress =>
                {
                    if (progress.Latent is { } latent) steps.Add(latent.AsReadOnlySpan<float>().ToArray());
                });
                if (Environment.GetEnvironmentVariable("HARTSY_DAMP_OUT") is { Length: > 0 } folder)
                    File.WriteAllBytes(Path.Combine(folder, $"zimage_{lane}_{prompt}_{width}x{height}.rgb"), rgb);
            });
        }
        return latents;
    }

    /// <summary>Runs one generation; the pipeline refuses a broken image after the last step, and the latents before it are the measurement.</summary>
    private void Attempt(string lane, string what, Action generate)
    {
        try
        {
            generate();
            output.WriteLine($"{lane}, {what}: image decoded");
        }
        catch (InvalidOperationException error)
        {
            output.WriteLine($"{lane}, {what}: REFUSED, {error.Message}");
        }
    }

    private static object Field(object owner, string name) =>
        owner.GetType().GetField(name, Private)?.GetValue(owner) ?? throw new InvalidOperationException($"{owner.GetType().Name}.{name} is not set.");

    private static int Bad(float[] values) => values.Count(v => !float.IsFinite(v));

    private static double Rel(float[] actual, float[] expected) => LongCatTestData.RelRms(actual, expected);
}
