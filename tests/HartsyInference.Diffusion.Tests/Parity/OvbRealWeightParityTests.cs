using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>Open Vision Banana against diffusers' <c>Flux2KleinPipeline</c> on real weights: the engine half of the comparison.</summary>
/// <remarks>It reads what <c>tests/python-reference/dump_ovb_reference.py</c> saved (noise, prompt embeddings, packed
/// reference latents, every step's latents, the decoded image), runs the pipeline <see cref="Flux2Recipe"/> builds for the
/// service stage by stage on the same inputs, and writes each stage to <c>engine.safetensors</c> beside the reference for
/// <c>tests/python-reference/compare_ovb_reference.py</c> to score; it asserts only that every stage was written. Lanes:
/// <b>engine</b> (its own text encoder and VAE encode, the saved noise), <b>pad</b> (the engine lane with diffusers' padding
/// rows of the prompt features), <b>dit</b> (diffusers' embeddings and reference tokens, so only the denoise loop and the
/// decode are the engine's) and <b>decode</b> (diffusers' final latent through the engine's VAE decoder). Optional timed runs
/// repeat the engine lane for the speed table.
/// <para>Environment: <c>OVB_PARITY_DIT</c> (the transformer's <c>diffusion_pytorch_model.safetensors.index.json</c>),
/// <c>OVB_PARITY_REF</c> (the reference root's <c>index.json</c>, which lists the task folders), and optionally
/// <c>OVB_PARITY_MODELS_ROOT</c> (holds the text encoder and the FLUX.2 VAE; side-model downloads stay off),
/// <c>OVB_PARITY_TIMED_RUNS</c> (default 0), <c>OVB_PARITY_VARIANT</c> (default <c>open-vision-banana-4b</c>) and
/// <c>OVB_PARITY_LOG</c> (<c>debug</c> for the engine's debug lines).</para></remarks>
[Trait("Category", "GpuIntegration")]
public sealed class OvbRealWeightParityTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("OVB_PARITY_DIT", "OVB_PARITY_REF")]
    public void TheEngineStagesAreWrittenBesideTheDiffusersReference()
    {
        string ditIndex = Environment.GetEnvironmentVariable("OVB_PARITY_DIT")!;
        string refIndex = Environment.GetEnvironmentVariable("OVB_PARITY_REF")!;
        string refRoot = Path.GetDirectoryName(Path.GetFullPath(refIndex))!;
        int timedRuns = int.TryParse(Environment.GetEnvironmentVariable("OVB_PARITY_TIMED_RUNS"), out int n) ? n : 0;
        string? modelsRoot = Environment.GetEnvironmentVariable("OVB_PARITY_MODELS_ROOT");
        string variant = Environment.GetEnvironmentVariable("OVB_PARITY_VARIANT") is { Length: > 0 } v ? v : "open-vision-banana-4b";

        KnobProfile knobs = KnobProfile.Create("ovb-real-parity").With(EngineKnobs.SideModelAutofetch, false);
        if (!string.IsNullOrWhiteSpace(modelsRoot))
            knobs = knobs.With(EngineKnobs.ModelsRoot, modelsRoot);
        using IDisposable pushed = knobs.Push();
        // OVB_PARITY_LOG=debug turns on the engine's debug lines ([VRAM], per-step and load timings) for profiling.
        Core.Logging.LogLevel previousLevel = Core.Logging.Logs.MinLevel;
        if (Environment.GetEnvironmentVariable("OVB_PARITY_LOG") == "debug")
            Core.Logging.Logs.MinLevel = Core.Logging.LogLevel.Debug;
        using IDisposable restoreLevel = new Restore(() => Core.Logging.Logs.MinLevel = previousLevel);
        using IBackend backend = GpuDevices.OpenCuda();

        // Wall-clock stage marks, so an external nvidia-smi trace can be split by stage.
        List<Dictionary<string, object>> marks = [];
        void Mark(string stage) => marks.Add(new() { ["stage"] = stage, ["unix_s"] = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0 });
        Mark("load");
        Stopwatch load = Stopwatch.StartNew();
        using IRecipePipeline built = new Flux2Recipe().Construct(new RecipeContext
        {
            CheckpointPath = Path.GetDirectoryName(Path.GetFullPath(ditIndex))!,
            Backend = backend,
            VariantHints = [variant],
        });
        load.Stop();
        Flux2EditRecipePipeline recipe = Assert.IsType<Flux2EditRecipePipeline>(built);
        Flux2EditPipeline pipeline = recipe.Pipeline;
        output.WriteLine($"load {load.Elapsed.TotalSeconds:F2} s");

        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(refIndex));
        List<Dictionary<string, object>> timings = [];
        bool firstTask = true;
        foreach (JsonElement task in index.RootElement.GetProperty("tasks").EnumerateArray())
        {
            string dir = Path.Combine(refRoot, task.GetString()!);
            using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
            string prompt = meta.RootElement.GetProperty("prompt").GetString()!;
            int steps = meta.RootElement.GetProperty("steps").GetInt32();
            float guidance = (float)meta.RootElement.GetProperty("guidance").GetDouble();

            using SafeTensorsLoader reference = new();
            reference.Load(Path.Combine(dir, "reference.safetensors"));
            ImageData photo = Photo(reference.GetTensor("image_in"));
            Dictionary<string, Tensor> written = new(StringComparer.Ordinal);
            try
            {
                // Engine lane: every stage the engine's own, only the noise injected.
                IrisZPrompt cond = recipe.Tokenize(prompt), uncond = recipe.Tokenize("");
                written["cond_ids"] = Ints(cond.Tokens);
                written["uncond_ids"] = Ints(uncond.Tokens);
                Mark($"{task.GetString()} text encode");
                Stopwatch text = Stopwatch.StartNew();
                Tensor condFeatures = pipeline.EncodePrompt(Flux2EditPipeline.CondSlot, cond);
                double condSeconds = text.Elapsed.TotalSeconds;
                Tensor uncondFeatures = pipeline.EncodePrompt(Flux2EditPipeline.UncondSlot, uncond);
                text.Stop();
                written["cond"] = HostF32(condFeatures);
                written["uncond"] = HostF32(uncondFeatures);

                using Tensor referenceImage = Flux2EditRecipePipeline.ToReferenceTensor(photo);
                written["ref_image"] = HostF32(referenceImage);
                Mark($"{task.GetString()} vae encode");
                Stopwatch vae = Stopwatch.StartNew();
                ReferenceLatentTokens[] engineTokens = pipeline.EncodeReferences([referenceImage]);
                vae.Stop();
                try
                {
                    written["ref_tokens"] = HostF32(engineTokens[0].Tokens);
                    Mark($"{task.GetString()} engine lane");
                    Run run = Denoise(backend, pipeline, condFeatures, uncondFeatures, engineTokens, reference, photo, steps, guidance,
                        "engine", written);
                    output.WriteLine($"{task.GetString()} engine lane: text {text.Elapsed.TotalSeconds:F2} s (cond {condSeconds:F2} s), "
                        + $"vae encode {vae.Elapsed.TotalSeconds:F2} s, {run}");
                    if (firstTask)
                        timings.Add(run.Timing("parity", text.Elapsed.TotalSeconds, vae.Elapsed.TotalSeconds, task.GetString()!, cold: true));

                    // Pad lane (bisect): the engine's own features for the real tokens, diffusers' for the padding rows past them,
                    // the engine's reference tokens. The DiT reads all 512 rows, so this splits the text gap into real and padding.
                    using Tensor padCond = WithPaddingRows(written["cond"], reference, "cond", cond.ValidLength);
                    using Tensor padUncond = WithPaddingRows(written["uncond"], reference, "uncond", uncond.ValidLength);
                    Mark($"{task.GetString()} pad lane");
                    Run pad = Denoise(backend, pipeline, padCond, padUncond, engineTokens, reference, photo, steps, guidance, "pad", written);
                    output.WriteLine($"{task.GetString()} pad lane: {pad}");
                }
                finally
                {
                    foreach (ReferenceLatentTokens tokens in engineTokens) tokens.Tokens.Dispose();
                }

                // DiT lane: diffusers' embeddings and reference tokens, so only the denoise loop and the decode are the engine's.
                using Tensor pyCond = reference.GetTensor("cond");
                using Tensor pyUncond = reference.GetTensor("uncond");
                using Tensor pyTokens = reference.GetTensor("ref_tokens");
                Mark($"{task.GetString()} dit lane");
                Run dit = Denoise(backend, pipeline, pyCond, pyUncond, [Grid(pyTokens, photo)], reference, photo, steps, guidance, "dit", written);
                output.WriteLine($"{task.GetString()} dit lane: {dit}");

                // Decode lane: diffusers' final latent through the engine's VAE decoder.
                using Tensor pyFinal = reference.GetTensor("final_latents");
                Mark($"{task.GetString()} decode lane");
                (int patH, int patW) = (photo.Height / 16, photo.Width / 16);
                written["decode_image"] = Rgb(pipeline.DecodeLatent(pyFinal, patH, patW), patW * 16, patH * 16);

                // The engine's decoder on both pictures, for the comparison with the release's own decode functions.
                using (Tensor pyImage = reference.GetTensor("image"))
                {
                    Decode(task.GetString()!, prompt, pyImage, "py", written);
                    Decode(task.GetString()!, prompt, written["engine_image"], "engine", written);
                }

                // Timed runs: the engine lane end to end, as Edit runs it (the prompt cache hits after the first encode, as it does in use).
                if (firstTask)
                {
                    for (int r = 0; r < timedRuns; r++)
                    {
                        Mark($"timed run {r + 1}");
                        Stopwatch warmText = Stopwatch.StartNew();
                        Tensor c = pipeline.EncodePrompt(Flux2EditPipeline.CondSlot, cond);
                        Tensor u = pipeline.EncodePrompt(Flux2EditPipeline.UncondSlot, uncond);
                        warmText.Stop();
                        using Tensor image = Flux2EditRecipePipeline.ToReferenceTensor(photo);
                        Stopwatch warmVae = Stopwatch.StartNew();
                        ReferenceLatentTokens[] tokens = pipeline.EncodeReferences([image]);
                        warmVae.Stop();
                        try
                        {
                            Run timed = Denoise(backend, pipeline, c, u, tokens, reference, photo, steps, guidance, null, null);
                            output.WriteLine($"timed run {r + 1}: text {warmText.Elapsed.TotalSeconds:F2} s, "
                                + $"vae encode {warmVae.Elapsed.TotalSeconds:F2} s, {timed}");
                            timings.Add(timed.Timing($"timed{r + 1}", warmText.Elapsed.TotalSeconds, warmVae.Elapsed.TotalSeconds,
                                task.GetString()!, cold: false));
                        }
                        finally
                        {
                            foreach (ReferenceLatentTokens t in tokens) t.Tokens.Dispose();
                        }
                    }
                }

                SafeTensorsWriter.Save(Path.Combine(dir, "engine.safetensors"), written);
                Assert.True(File.Exists(Path.Combine(dir, "engine.safetensors")));
                Assert.Equal(3 * steps, written.Keys.Count(k => k.Contains("_latents_step_", StringComparison.Ordinal)));
            }
            finally
            {
                foreach (Tensor t in written.Values) t.Dispose();
            }
            firstTask = false;
        }
        Mark("end");
        File.WriteAllText(Path.Combine(refRoot, "engine_timings.json"), JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["load_s"] = load.Elapsed.TotalSeconds,
            ["runs"] = timings,
            ["marks"] = marks,
        }, new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Writes the three task prompts as the vision route builds them to <c>OVB_PARITY_PROMPTS_OUT</c>, for the reference.</summary>
    /// <remarks>The segment prompt is for <see cref="SegmentClasses"/> under <see cref="OvbPerception.Seed"/>'s first legend.</remarks>
    [PromptsOutFact]
    public void TheEnginePromptsAreWrittenForTheReference()
    {
        string dir = Environment.GetEnvironmentVariable(PromptsOutFactAttribute.Variable)!;
        Directory.CreateDirectory(dir);
        IReadOnlyList<OvbLegendEntry> legend = OvbLegend.Build(SegmentClasses, unchecked(OvbPerception.Seed * 7919));
        File.WriteAllText(Path.Combine(dir, "segment.txt"), OvbPrompts.SemanticSegmentation(legend));
        File.WriteAllText(Path.Combine(dir, "depth.txt"), OvbPrompts.Depth);
        File.WriteAllText(Path.Combine(dir, "normal.txt"), OvbPrompts.Normals);
        File.WriteAllText(Path.Combine(dir, "segment_legend.json"), JsonSerializer.Serialize(
            legend.Select(e => new Dictionary<string, object> { ["name"] = e.Name, ["rgb"] = new int[] { e.R, e.G, e.B } })));
        Assert.Equal(4, Directory.GetFiles(dir).Length);
    }

    /// <summary>The class list the comparison segments, the one the COCO protocol uses.</summary>
    private static readonly string[] SegmentClasses = ["person", "car", "bus", "bicycle", "dog"];

    private sealed class PromptsOutFactAttribute : FactAttribute
    {
        public const string Variable = "OVB_PARITY_PROMPTS_OUT";

        public PromptsOutFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(Variable)))
                Skip = $"SKIPPED: {Variable} is unset; no prompts were written.";
        }
    }

    /// <summary>One denoise loop from the saved noise; with a <paramref name="lane"/>, each step's latent and the image are kept.</summary>
    private static Run Denoise(IBackend backend, Flux2EditPipeline pipeline, Tensor cond, Tensor uncond, IReadOnlyList<ReferenceLatentTokens> tokens,
        SafeTensorsLoader reference, ImageData photo, int steps, float guidance, string? lane, Dictionary<string, Tensor>? written)
    {
        using Tensor saved = reference.GetTensor("noise");
        // The pipeline disposes injected noise when it has packed it, so it gets a copy of the saved tensor.
        Tensor noise = HostF32(saved);
        TextToImageRequest request = new()
        {
            Prompt = "",
            Width = photo.Width,
            Height = photo.Height,
            Steps = steps,
            CfgScale = guidance,
            Seed = 0,
            InitialNoise = noise,
        };
        List<double> stepEnds = [];
        Stopwatch clock = Stopwatch.StartNew();
        (byte[] rgb, int width, int height, _) = pipeline.EditFromTokens(cond, uncond, tokens, request, progress =>
        {
            // The step's kernels are queued; the clock reads after they finish, so the split between steps and decode is real.
            backend.Sync();
            stepEnds.Add(clock.Elapsed.TotalSeconds);
            if (lane is not null)
                written![$"{lane}_latents_step_{progress.Step - 1:D2}"] = HostF32(progress.Latent!);
        });
        clock.Stop();
        if (lane is not null)
            written![$"{lane}_image"] = Rgb(rgb, width, height);
        return new Run(stepEnds.ToArray(), clock.Elapsed.TotalSeconds);
    }

    private sealed record Run(double[] StepEnds, double Total)
    {
        /// <summary>The first step includes the DiT upload; the steady rate is the mean of the rest.</summary>
        public double FirstStep => StepEnds[0];

        public double SteadyStep => StepEnds.Length > 1 ? (StepEnds[^1] - StepEnds[0]) / (StepEnds.Length - 1) : StepEnds[0];

        /// <summary>From the last step's end to the image: the DiT release, the un-normalize and the VAE decode.</summary>
        public double Decode => Total - StepEnds[^1];

        public Dictionary<string, object> Timing(string name, double text, double vaeEncode, string task, bool cold) => new()
        {
            ["name"] = name,
            ["task"] = task,
            ["text_encode_s"] = text,
            ["text_encode_cold"] = cold,
            ["vae_encode_s"] = vaeEncode,
            ["first_step_s"] = FirstStep,
            ["steady_step_s"] = SteadyStep,
            ["denoise_s"] = StepEnds[^1],
            ["decode_s"] = Decode,
            ["loop_total_s"] = Total,
        };

        public override string ToString() =>
            $"first step {FirstStep:F2} s, steady {SteadyStep:F3} s/step, denoise {StepEnds[^1]:F2} s, decode {Decode:F2} s, total {Total:F2} s";
    }

    /// <summary><see cref="OvbDecoder"/> on one picture: segment labels under the prompt's legend, inverse depth, or normals.</summary>
    private static void Decode(string task, string prompt, Tensor image, string source, Dictionary<string, Tensor> written)
    {
        int width = (int)image.Shape[1], height = (int)image.Shape[0];
        byte[] rgb = Bytes(image);
        switch (task)
        {
            case "segment":
                IReadOnlyList<OvbLegendEntry> legend = OvbLegend.Build(SegmentClasses, unchecked(OvbPerception.Seed * 7919));
                Assert.Equal(OvbPrompts.SemanticSegmentation(legend), prompt);
                (byte[] labels, _) = OvbDecoder.SnapToLegend(rgb, width, height, legend.Select(e => (e.R, e.G, e.B)).ToArray());
                written[$"ovbdec_{source}_labels"] = Floats(labels.Select(b => (float)b).ToArray(), height, width);
                break;
            case "depth":
                written[$"ovbdec_{source}_depth"] = Floats(OvbDecoder.DepthFromRgb(rgb, width, height), height, width);
                break;
            case "normal":
                (float[] normals, bool[] valid) = OvbDecoder.NormalsFromRgb(rgb, width, height);
                written[$"ovbdec_{source}_normals"] = Floats(normals, height, width, 3);
                written[$"ovbdec_{source}_valid"] = Floats(valid.Select(v => v ? 1f : 0f).ToArray(), height, width);
                break;
        }
    }

    private static Tensor Floats(float[] values, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static byte[] Bytes(Tensor image)
    {
        ReadOnlySpan<float> values = image.AsReadOnlySpan<float>();
        byte[] rgb = new byte[values.Length];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)values[i];
        return rgb;
    }

    /// <summary>A copy of the engine's <paramref name="features"/> with diffusers' padding rows from <paramref name="validLength"/> on.</summary>
    private static Tensor WithPaddingRows(Tensor features, SafeTensorsLoader reference, string name, int validLength)
    {
        Tensor mixed = HostF32(features);
        if (validLength <= 0)
            return mixed;
        using Tensor saved = reference.GetTensor(name);
        Assert.Equal(features.Shape, saved.Shape);
        int width = (int)features.Shape[2];
        saved.AsReadOnlySpan<float>()[(validLength * width)..].CopyTo(mixed.AsSpan<float>()[(validLength * width)..]);
        return mixed;
    }

    private sealed class Restore(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    private static ReferenceLatentTokens Grid(Tensor tokens, ImageData photo) => new(tokens, photo.Height / 16, photo.Width / 16);

    /// <summary>The photo diffusers fed the VAE, saved as <c>[H, W, 3]</c> floats in 0..255.</summary>
    private static ImageData Photo(Tensor saved)
    {
        using Tensor owned = saved;
        int height = (int)owned.Shape[0], width = (int)owned.Shape[1];
        ReadOnlySpan<float> values = owned.AsReadOnlySpan<float>();
        byte[] rgb = new byte[values.Length];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)values[i];
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>A host F32 copy of <paramref name="source"/>, wherever it lives and whatever its float type.</summary>
    private static Tensor HostF32(Tensor source)
    {
        Tensor copy = new(source.Shape, DType.F32);
        if (source.DType == DType.F32)
        {
            source.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
            return copy;
        }
        using Tensor wide = source.CastTo(DType.F32);
        wide.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    private static Tensor Rgb(byte[] rgb, int width, int height)
    {
        Tensor image = new(new TensorShape(height, width, 3), DType.F32);
        Span<float> values = image.AsSpan<float>();
        for (int i = 0; i < rgb.Length; i++) values[i] = rgb[i];
        return image;
    }

    private static Tensor Ints(int[] ids)
    {
        Tensor tensor = new(new TensorShape(ids.Length), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < ids.Length; i++) values[i] = ids[i];
        return tensor;
    }
}
