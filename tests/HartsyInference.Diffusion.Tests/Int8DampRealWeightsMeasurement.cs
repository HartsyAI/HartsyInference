using System.Reflection;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The F16 block loop against the F32 one on real INT8 weights, step by step from one seed: without a LoRA, with one that rides beside
/// the damped weights, and (Z-Image) with one merged into them. F32 damps nothing, so it is the reference. There is no LoRA file for either
/// model here, so the deltas are random matrices at a tenth of the weights' RMS; both lanes get the same ones. Prints the relative RMS of
/// the latents and the count of non-finite values, and fails only on a non-finite one. Images go to <c>HARTSY_DAMP_OUT</c> as raw RGB.</summary>
[Trait("Category", "Integration")]
[Trait("Category", "GpuIntegration")]
public sealed class Int8DampRealWeightsMeasurement(ITestOutputHelper output)
{
    private const string ZImage = "HARTSY_ZIMAGE_INT8", Ideogram = "HARTSY_IDEOGRAM4_INT8";
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
    private const int Rank = 4, Side = 512;

    /// <summary>The latents of every step by variant name.</summary>
    private readonly Dictionary<string, List<float[]>> _f16 = [], _f32 = [];
    private int[] _damped = [];
    private float _deltaStd;

    [RealWeightsFact(ZImage)]
    public void ZImageTurbo()
    {
        string lora = Path.Combine(Path.GetTempPath(), $"hartsy-damp-{Guid.NewGuid():N}.safetensors");
        try
        {
            foreach (bool f16 in new[] { true, false })
            {
                using IDisposable knobs = Knobs(f16);
                using CudaBackend backend = GpuDevices.OpenCuda();
                using (IRecipePipeline recipe = Build(new ZImageRecipe(), ZImage, backend, loras: null))
                {
                    ZImageTransformer transformer = (ZImageTransformer)Field(Field(recipe, "_pipeline"), "_transformer");
                    AdjunctGate gate = Attach([.. transformer.EnumerateWeights()], f16, out List<IDisposable> deltas);
                    ZImageRun(recipe, f16, "plain");
                    using (gate.Enable(1f)) ZImageRun(recipe, f16, "LoRA beside");
                    // What the delta did before it was damped with its base weight: 64 times too strong.
                    if (f16) using (gate.Enable(64f)) ZImageRun(recipe, f16, "LoRA beside, undamped");
                    foreach (IDisposable delta in deltas) delta.Dispose();
                }
                if (f16) WriteZImageLora(lora);
                LoraStack stack = new() { Entries = [new LoraEntry { Model = lora }] };
                using IRecipePipeline merged = Build(new ZImageRecipe(), ZImage, backend, stack);
                ZImageRun(merged, f16, "LoRA merged");
            }
        }
        finally
        {
            File.Delete(lora);
        }
        Report();
    }

    /// <summary>Two steps, because the second 9.3B transformer streams from disk on a 12 GB card.</summary>
    [RealWeightsFact(Ideogram)]
    public void Ideogram4()
    {
        const string prompt = """{"high_level_description":"A red fox standing in fresh snow at dawn.","style_description":{"aesthetics":"crisp","lighting":"soft dawn light","medium":"photograph","photo":"85mm"},"compositional_deconstruction":{"background":"snowy field","elements":[{"type":"obj","desc":"a red fox facing the camera"}]}}""";
        foreach (bool f16 in new[] { true, false })
        {
            using IDisposable knobs = Knobs(f16);
            using CudaBackend backend = GpuDevices.OpenCuda();
            using IRecipePipeline recipe = Build(new Ideogram4Recipe(), Ideogram, backend, loras: null);
            Ideogram4Pipeline pipeline = (Ideogram4Pipeline)Field(recipe, "_pipeline");
            AdjunctGate gate = Attach([.. ((Ideogram4Transformer)Field(recipe, "_conditional")).EnumerateWeights()], f16, out List<IDisposable> deltas);
            WeightedTokenSequence tokens = (WeightedTokenSequence)recipe.GetType().GetMethod("EncodeWeighted", Private)!.Invoke(recipe, [prompt])!;
            TextToImageRequest request = new() { Prompt = "", NegativePrompt = "", Width = Side, Height = Side, Steps = 2, CfgScale = 7f, Seed = 42 };
            Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.Turbo12 with { Name = "two steps", NumSteps = 2, GuidanceSchedule = [3f, 7f] };
            Generate("plain");
            using (gate.Enable(1f)) Generate("LoRA beside");
            foreach (IDisposable delta in deltas) delta.Dispose();

            void Generate(string variant) => Record(f16, "ideogram4", variant,
                progress => { (byte[] rgb, int w, int h, _) = pipeline.GenerateFromTokens(tokens.Tokens, request, preset, progress); return (rgb, w, h); });
        }
        Report();
    }

    private void ZImageRun(IRecipePipeline recipe, bool f16, string variant)
    {
        // One step through the recipe fills its prompt cache; the recorded run takes the embedding from there.
        ImageRequest request = new() { Prompt = "a red fox standing in fresh snow at dawn, photograph", Width = Side, Height = Side, Steps = 1, CfgScale = 1f, Seed = 42 };
        Attempt(() => recipe.Generate(request, ImageEffectiveSettings.Of(request), null, CancellationToken.None));
        Tensor caption = (Tensor)Field(recipe, "_cachedPositive");
        TextToImageRequest inner = new() { Prompt = "", NegativePrompt = "", Width = Side, Height = Side, Steps = 8, CfgScale = 1f, Seed = 42 };
        Record(f16, "zimage", variant, progress =>
        {
            (byte[] rgb, int w, int h, _) = ((ZImagePipeline)Field(recipe, "_pipeline")).GenerateFromEmbeddings(caption, inner, onProgress: progress);
            return (rgb, w, h);
        });
    }

    private void Record(bool f16, string model, string variant, Func<Action<GenerationProgress>, (byte[] Rgb, int Width, int Height)> generate)
    {
        List<float[]> steps = (f16 ? _f16 : _f32)[variant] = [];
        string lane = f16 ? "f16" : "f32";
        string? refusal = Attempt(() =>
        {
            (byte[] rgb, int width, int height) = generate(progress =>
            {
                if (progress.Latent is { } latent) steps.Add(latent.AsReadOnlySpan<float>().ToArray());
            });
            if (Environment.GetEnvironmentVariable("HARTSY_DAMP_OUT") is { Length: > 0 } folder)
                File.WriteAllBytes(Path.Combine(folder, $"{model}_{variant.Replace(", ", "-").Replace(' ', '-')}_{lane}_{width}x{height}.rgb"), rgb);
        });
        output.WriteLine($"{lane}, {variant}: {refusal ?? "image decoded"}");
    }

    /// <summary>Hangs one gated random delta on each weight the F16 lane damps, the same ones by position in both lanes.</summary>
    private AdjunctGate Attach(Tensor[] weights, bool f16, out List<IDisposable> deltas)
    {
        if (f16)
        {
            _damped = [.. Enumerable.Range(0, weights.Length).Where(i => weights[i].OutputDamp != 1f && weights[i].DType == DType.I8)];
            _deltaStd = 0.1f * _damped.Average(i => Rms(weights[i]));
            output.WriteLine(FormattableString.Invariant($"{_damped.Length} INT8 weights are damped; delta RMS {_deltaStd:E2}"));
        }
        Assert.NotEmpty(_damped);
        AdjunctGate gate = new();
        deltas = [];
        foreach (int index in _damped)
        {
            Tensor weight = weights[index];
            (Tensor down, Tensor up) = Delta(weight.Shape[0], weight.Shape[1], index);
            weight.LowRankAdjunct = new LowRankAdjunct { Terms = [new LowRankAdjunctTerm { Down = down, Up = up, Scale = 1f, Gate = gate }] };
            deltas.Add(down);
            deltas.Add(up);
        }
        return gate;
    }

    private (Tensor Down, Tensor Up) Delta(long rows, long columns, int seed) =>
        (LongCatTestData.Random(new TensorShape(Rank, columns), 2 * seed, 0.05f),
            LongCatTestData.Random(new TensorShape(rows, Rank), 2 * seed + 1, _deltaStd / (0.05f * MathF.Sqrt(Rank))));

    private void WriteZImageLora(string path)
    {
        Dictionary<string, Tensor> tensors = [];
        for (int layer = 0; layer < 30; layer++)
        {
            Add($"diffusion_model.layers.{layer}.attention.to_out.0", 3840, 3840, 1000 + layer);
            Add($"diffusion_model.layers.{layer}.feed_forward.w3", 10240, 3840, 2000 + layer);
        }
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values) tensor.Dispose();

        void Add(string key, long rows, long columns, int seed) =>
            (tensors[key + ".lora_down.weight"], tensors[key + ".lora_up.weight"]) = Delta(rows, columns, seed);
    }

    private static float Rms(Tensor weight)
    {
        double sum = 0;
        ReadOnlySpan<sbyte> levels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(weight.AsReadOnlySpan<byte>());
        ReadOnlySpan<float> scales = weight.QuantInfo!.RowScale!.AsReadOnlySpan<float>();
        int columns = (int)weight.Shape[1];
        for (int i = 0; i < levels.Length; i++)
        {
            double value = levels[i] * scales[scales.Length == 1 ? 0 : i / columns];
            sum += value * value;
        }
        return (float)Math.Sqrt(sum / levels.Length);
    }

    private void Report()
    {
        foreach ((string variant, List<float[]> f16) in _f16)
        {
            List<float[]> f32 = _f32[_f32.ContainsKey(variant) ? variant : "LoRA beside"];
            for (int step = 0; step < Math.Min(f16.Count, f32.Count); step++)
            {
                output.WriteLine(FormattableString.Invariant(
                    $"{variant}, step {step + 1}: F16 against F32 {Rel(f16[step], f32[step]):E2}, F32 against F32 without the LoRA {Rel(f32[step], _f32["plain"][step]):E2}, ")
                    + $"non-finite {Bad(f16[step])}/{Bad(f32[step])}");
            }
        }
        Assert.All(_f16.Where(v => _f32.ContainsKey(v.Key)), v => Assert.True(v.Value.Count > 0 && v.Value.TrueForAll(s => Bad(s) == 0), v.Key));
    }

    private static IDisposable Knobs(bool f16) => KnobProfile.Create("int8-damp").With(EngineKnobs.DitF16, f16)
        .With(EngineKnobs.ModelsRoot, Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS")).Push();

    private static IRecipePipeline Build(IArchitectureRecipe recipe, string checkpoint, CudaBackend backend, LoraStack? loras) =>
        recipe.Construct(new RecipeContext { CheckpointPath = Environment.GetEnvironmentVariable(checkpoint)!, Backend = backend, Loras = loras });

    /// <summary>Runs one generation. The pipeline refuses a broken image after the last step, and the latents before it are the measurement.</summary>
    private static string? Attempt(Action generate)
    {
        try
        {
            generate();
            return null;
        }
        catch (InvalidOperationException error)
        {
            return "REFUSED, " + error.Message;
        }
    }

    private static object Field(object owner, string name) =>
        owner.GetType().GetField(name, Private)?.GetValue(owner) ?? throw new InvalidOperationException($"{owner.GetType().Name}.{name} is not set.");

    private static int Bad(float[] values) => values.Count(v => !float.IsFinite(v));

    private static double Rel(float[] actual, float[] expected) => LongCatTestData.RelRms(actual, expected);
}
