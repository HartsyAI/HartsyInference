using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>FLUX.2 Klein 9B on its real weights: the engine half of the layer diff against diffusers' <c>Flux2Transformer2DModel</c>.</summary>
/// <remarks>It builds the pipeline <see cref="Flux2Recipe"/> builds for the service, encodes the prompt, draws the noise, and writes to
/// <c>KLEIN_PARITY_OUT</c>: <c>inputs.safetensors</c> (noise, cond and, under guidance, uncond), <c>engine.safetensors</c> (the streams after
/// the embedders and after each block of the first forward, and the latent after every step) and <c>engine.json</c> (settings, timings).
/// <c>tests/python-reference/compare_klein_dit.py</c> then runs diffusers on the same inputs and scores every stage, so the comparison is
/// the DiT, the schedule and the Euler loop; the text encoder is compared by the tap tools in <c>tools/ovb/PYTHON_COMPARISON.md</c>.
/// <para>Environment: <c>KLEIN_PARITY_DIT</c> (the checkpoint), <c>KLEIN_PARITY_OUT</c>, and optionally <c>KLEIN_PARITY_VARIANT</c>
/// (default <c>klein-9b</c>), <c>KLEIN_PARITY_SIZE</c> (default 512), <c>KLEIN_PARITY_STEPS</c> (4), <c>KLEIN_PARITY_CFG</c> (1),
/// <c>KLEIN_PARITY_PROMPT</c>, <c>KLEIN_PARITY_F16</c> (<c>0</c> runs the block loop in F32) and <c>KLEIN_PARITY_MODELS_ROOT</c>.
/// Side-model downloads stay off.</para></remarks>
[Trait("Category", "GpuIntegration")]
public sealed class Klein9BRealWeightParityTests(ITestOutputHelper output)
{
    [KleinParityFact]
    public void TheEngineStagesAreWrittenForTheReference()
    {
        string checkpoint = Setting("KLEIN_PARITY_DIT", "");
        string outDir = Setting("KLEIN_PARITY_OUT", "");
        Directory.CreateDirectory(outDir);
        string variant = Setting("KLEIN_PARITY_VARIANT", "klein-9b");
        int size = int.Parse(Setting("KLEIN_PARITY_SIZE", "512"), CultureInfo.InvariantCulture);
        int steps = int.Parse(Setting("KLEIN_PARITY_STEPS", "4"), CultureInfo.InvariantCulture);
        float cfg = float.Parse(Setting("KLEIN_PARITY_CFG", "1"), CultureInfo.InvariantCulture);
        string prompt = Setting("KLEIN_PARITY_PROMPT", "a red fox sitting in fresh snow at sunrise, sharp fur detail");
        bool f16 = Setting("KLEIN_PARITY_F16", "1") != "0";

        KnobProfile knobs = KnobProfile.Create("klein-real-parity").With(EngineKnobs.SideModelAutofetch, false).With(EngineKnobs.DitF16, f16);
        if (Setting("KLEIN_PARITY_MODELS_ROOT", "") is { Length: > 0 } modelsRoot)
            knobs = knobs.With(EngineKnobs.ModelsRoot, modelsRoot);
        using IDisposable pushed = knobs.Push();
        using IBackend backend = GpuDevices.OpenCuda();

        Stopwatch clock = Stopwatch.StartNew();
        using IRecipePipeline built = new Flux2Recipe().Construct(new RecipeContext
        {
            CheckpointPath = checkpoint,
            Backend = backend,
            VariantHints = [variant],
        });
        double loadSeconds = clock.Elapsed.TotalSeconds;
        Flux2EditRecipePipeline recipe = Assert.IsType<Flux2EditRecipePipeline>(built);
        Flux2EditPipeline pipeline = recipe.Pipeline;

        Dictionary<string, Tensor> inputs = new(StringComparer.Ordinal), stages = new(StringComparer.Ordinal);
        try
        {
            clock.Restart();
            bool guided = CfgHelper.IsGuidanceActive(cfg);
            Tensor cond = pipeline.EncodePrompt(Flux2EditPipeline.CondSlot, recipe.TokenizeWeighted(prompt));
            inputs["cond"] = HostF32(cond, 1f);
            Tensor? uncond = guided ? pipeline.EncodePrompt(Flux2EditPipeline.UncondSlot, recipe.TokenizeWeighted("")) : null;
            if (uncond is not null)
                inputs["uncond"] = HostF32(uncond, 1f);
            double encodeSeconds = clock.Elapsed.TotalSeconds;
            inputs["noise"] = SeedGenerator.CreateNoise(new TensorShape(1, 128, size / 16, size / 16), 42);

            // The first forward only: the cond pass of step 0, on the inputs the reference reads.
            float scale = pipeline.Transformer.StageScale;
            pipeline.Transformer.StageTap = (name, stream) =>
            {
                if (!stages.ContainsKey(name))
                    stages[name] = HostF32(stream, 1f / scale);
            };
            List<double> stepEnds = [];
            clock.Restart();
            pipeline.EditFromTokens(cond, uncond, [], new TextToImageRequest
            {
                Prompt = "",
                Width = size,
                Height = size,
                Steps = steps,
                CfgScale = cfg,
                Seed = 42,
                // The pipeline disposes injected noise once it has packed it.
                InitialNoise = HostF32(inputs["noise"], 1f),
            }, progress =>
            {
                backend.Sync();
                stepEnds.Add(clock.Elapsed.TotalSeconds);
                stages[$"latent.{progress.Step - 1}"] = HostF32(progress.Latent!, 1f);
            });
            pipeline.Transformer.StageTap = null;

            Assert.Equal(steps, stepEnds.Count);
            Assert.Equal(2 + 2 * 8 + 24 + steps, stages.Count);
            Assert.All(stages, stage => Assert.True(AllFinite(stage.Value), $"{stage.Key} is not finite"));
            SafeTensorsWriter.Save(Path.Combine(outDir, "inputs.safetensors"), inputs);
            SafeTensorsWriter.Save(Path.Combine(outDir, "engine.safetensors"), stages);
            File.WriteAllText(Path.Combine(outDir, "engine.json"), JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["checkpoint"] = checkpoint,
                ["variant"] = variant,
                ["prompt"] = prompt,
                ["size"] = size,
                ["steps"] = steps,
                ["cfg"] = cfg,
                ["f16Blocks"] = pipeline.Transformer.F16BlockLoop,
                ["streamedBlocks"] = pipeline.LastStreamedBlocks,
                ["textEncoder"] = recipe.TextEncoderBuild ?? "",
                ["loadSeconds"] = loadSeconds,
                ["encodeSeconds"] = encodeSeconds,
                ["stepEndSeconds"] = stepEnds,
            }, new JsonSerializerOptions { WriteIndented = true }));
            string ends = string.Join(", ", stepEnds.Select(end => end.ToString("F1", CultureInfo.InvariantCulture)));
            output.WriteLine($"load {loadSeconds:F1} s, encode {encodeSeconds:F1} s, steps end at {ends} s, "
                + $"{pipeline.LastStreamedBlocks} of 32 blocks streamed");
        }
        finally
        {
            foreach (Tensor tensor in inputs.Values.Concat(stages.Values)) tensor.Dispose();
        }
    }

    private static string Setting(string variable, string fallback) =>
        Environment.GetEnvironmentVariable(variable) is { Length: > 0 } value ? value : fallback;

    private static bool AllFinite(Tensor tensor)
    {
        foreach (float value in tensor.AsReadOnlySpan<float>())
        {
            if (!float.IsFinite(value))
                return false;
        }
        return true;
    }

    /// <summary>A host F32 copy of <paramref name="source"/> times <paramref name="scale"/>.</summary>
    private static Tensor HostF32(Tensor source, float scale)
    {
        using Tensor? wide = source.DType == DType.F32 ? null : source.CastTo(DType.F32);
        Tensor copy = new(source.Shape, DType.F32);
        ReadOnlySpan<float> from = (wide ?? source).AsReadOnlySpan<float>();
        Span<float> to = copy.AsSpan<float>();
        for (int i = 0; i < to.Length; i++)
            to[i] = from[i] * scale;
        return copy;
    }

    /// <summary>Skipped without the two required variables or a CUDA device; <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> runs it regardless.</summary>
    private sealed class KleinParityFactAttribute : FactAttribute
    {
        public KleinParityFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1")
                return;
            Skip = RealWeightsFactAttribute.MissingFileSkip(["KLEIN_PARITY_DIT"]);
            if (Skip is null && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("KLEIN_PARITY_OUT")))
                Skip = "SKIPPED: KLEIN_PARITY_OUT names no folder to write to.";
            if (Skip is null && GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}
