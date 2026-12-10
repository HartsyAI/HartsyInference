using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine;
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
/// <c>tests/python-reference/compare_ovb_reference.py</c> to score, and asserts the bounds below on every task. Lanes:
/// <b>engine</b> (its own text encoder and VAE encode, the saved noise), <b>pad</b> (the engine lane with diffusers' padding
/// rows of the prompt features), <b>dit</b> (diffusers' embeddings and reference tokens, so only the denoise loop and the
/// decode are the engine's) and <b>decode</b> (diffusers' final latent through the engine's VAE decoder). Optional timed runs
/// repeat the engine lane for the speed table.
/// <para>Environment: <c>OVB_PARITY_DIT</c> (the transformer's <c>diffusion_pytorch_model.safetensors.index.json</c>),
/// <c>OVB_PARITY_REF</c> (the reference root's <c>index.json</c>, which lists the task folders), and optionally
/// <c>OVB_PARITY_MODELS_ROOT</c> (holds the text encoder and the FLUX.2 VAE; side-model downloads stay off),
/// <c>OVB_PARITY_TIMED_RUNS</c> (default 0), <c>OVB_PARITY_COLD_ENCODE</c> (<c>1</c>: each timed run misses the prompt cache, as
/// diffusers always does), <c>OVB_PARITY_VARIANT</c> (default <c>open-vision-banana-4b</c>), <c>OVB_PARITY_LOWVRAM</c>
/// (<c>on</c> streams every DiT block, <c>off</c> keeps them all resident; unset leaves the automatic placement) and
/// <c>OVB_PARITY_LOG</c> (<c>debug</c> for the engine's debug lines). <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> turns a missing input into a failure.</para>
/// <para>Bounds, against diffusers bf16 at the release pins, measured on the RTX 3060 (4B, F16 DiT) for COCO 000000032887
/// segment / depth / normal and 000000065350 segment. Final latent relative RMS: dit lane 0.022 / 0.033 / 0.035 / 0.063,
/// pad lane 0.022 / 0.041 / 0.058 / 0.042, and diffusers' own bf16 sits 0.022-0.035 from fp32; the bound is 0.10. The engine
/// lane measured 0.25 / 0.55 / 0.66 / 0.44 with every padding row of the prompt features at rotary position 1, and measures
/// 0.038 / 0.118 / 0.170 / 0.131 with each at its own index; it has its own per-task bounds
/// (<see cref="EngineLaneFinalLatentRelRms"/>), asserted in <see cref="TheEngineLaneReachesThePadLane"/>. Decode lane PSNR
/// 61.4 / 53.7 / 50.2 / 58.9 dB; the bound is 45 dB. Token ids must be equal.</para></remarks>
[Trait("Category", "GpuIntegration")]
public sealed partial class OvbRealWeightParityTests(ITestOutputHelper output)
{
    /// <summary>Final-latent relative RMS bound for the dit and pad lanes.</summary>
    private const double FinalLatentRelRms = 0.10;

    /// <summary>Final-latent relative RMS bound for the engine lane, per task: segment 0.16, depth 0.15, normal 0.21.</summary>
    /// <remarks>Set from the 3060 measurements with the padding rows at their reference positions: segment 0.038
    /// (000000032887) and 0.131 (000000065350), depth 0.118, normal 0.170. With every padding row at position 1 the same
    /// tasks measured 0.254 and 0.441, 0.546, 0.656, so that convention misses every bound, by 1.6x at the least. The lane cannot
    /// take the dit and pad lanes' 0.10: what is left is text-encoder precision and reference noise, both in the padding
    /// rows the DiT reads. The shipped Qwen3-4B file is fp8-mixed, about four times bf16's per-row error against fp32 (with
    /// diffusers' own bf16 encoder weights the engine measures 0.032 / 0.081 / 0.120), and the dump is itself loose there:
    /// diffusers' bf16 DiT given the fp32 text features lands 0.034 / 0.080 / 0.123 from it, which is the floor.</remarks>
    private static double EngineLaneFinalLatentRelRms(string task) => task switch
    {
        "segment" => 0.16,
        "depth" => 0.15,
        "normal" => 0.21,
        _ => throw new InvalidOperationException($"No engine-lane bound is set for task '{task}'; measure it first."),
    };

    /// <summary>Decode-lane PSNR floor in dB.</summary>
    private const double DecodePsnrDb = 45.0;

    [OvbParityFact(Cuda = true)]
    public void TheEngineStagesAreWrittenBesideTheDiffusersReference()
    {
        string ditIndex = RequiredFile("OVB_PARITY_DIT");
        string refIndex = RequiredFile("OVB_PARITY_REF");
        string refRoot = Path.GetDirectoryName(Path.GetFullPath(refIndex))!;
        int timedRuns = int.TryParse(Environment.GetEnvironmentVariable("OVB_PARITY_TIMED_RUNS"), out int n) ? n : 0;
        bool coldEncode = Environment.GetEnvironmentVariable("OVB_PARITY_COLD_ENCODE") == "1";
        string variant = Environment.GetEnvironmentVariable("OVB_PARITY_VARIANT") is { Length: > 0 } v ? v : "open-vision-banana-4b";

        using IDisposable pushed = PushKnobs();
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
            if (task.GetString() == "depth")
                Assert.Equal(OvbPrompts.Depth, prompt);
            else if (task.GetString() == "normal")
                Assert.Equal(OvbPrompts.Normals, prompt);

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
                        if (coldEncode)
                        {
                            // Another prompt in both slots, untimed, so the timed encode misses the cache as diffusers' always does.
                            IrisZPrompt other = recipe.Tokenize("cold cache");
                            TimedEncode(pipeline, Flux2EditPipeline.CondSlot, other, $"run {r + 1} evict cond");
                            TimedEncode(pipeline, Flux2EditPipeline.UncondSlot, other, $"run {r + 1} evict uncond");
                        }
                        Stopwatch warmText = Stopwatch.StartNew();
                        Tensor c = TimedEncode(pipeline, Flux2EditPipeline.CondSlot, cond, $"run {r + 1} cond");
                        Tensor u = TimedEncode(pipeline, Flux2EditPipeline.UncondSlot, uncond, $"run {r + 1} uncond");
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
                Assert.Equal(3 * steps, written.Keys.Count(k => k.Contains("_latents_step_", StringComparison.Ordinal)));
                AssertWithinBounds(task.GetString()!, steps, reference, written, ["pad", "dit"]);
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

    /// <summary>The engine lane against its per-task bounds, from the files the GPU fact wrote.</summary>
    /// <remarks>It does not reach the pad lane's 0.10; <see cref="EngineLaneFinalLatentRelRms"/> says why and what the bounds
    /// are set from. Padding rows at the wrong rotary positions fail every one of them.</remarks>
    [OvbParityFact]
    public void TheEngineLaneReachesThePadLane()
    {
        string refIndex = RequiredFile("OVB_PARITY_REF");
        string refRoot = Path.GetDirectoryName(Path.GetFullPath(refIndex))!;
        using IDisposable pushed = PushKnobs();
        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(refIndex));
        foreach (JsonElement task in index.RootElement.GetProperty("tasks").EnumerateArray())
        {
            string dir = Path.Combine(refRoot, task.GetString()!);
            using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
            using SafeTensorsLoader reference = new();
            reference.Load(Path.Combine(dir, "reference.safetensors"));
            using SafeTensorsLoader engine = new();
            engine.Load(Path.Combine(dir, "engine.safetensors"));
            AssertWithinBounds(task.GetString()!, meta.RootElement.GetProperty("steps").GetInt32(), reference,
                engine.GetAllTensors(), ["engine"]);
        }
    }

    /// <summary>Token ids equal, each named lane's final latent within its bound of diffusers' (<see cref="FinalLatentRelRms"/>,
    /// or <see cref="EngineLaneFinalLatentRelRms"/> for the engine lane), and the decode lane above <see cref="DecodePsnrDb"/>.</summary>
    private void AssertWithinBounds(string task, int steps, SafeTensorsLoader reference, IReadOnlyDictionary<string, Tensor> engine,
        string[] lanes)
    {
        foreach (string ids in new[] { "cond_ids", "uncond_ids" })
        {
            using Tensor expected = reference.GetTensor(ids);
            Assert.True(expected.AsReadOnlySpan<float>().SequenceEqual(engine[ids].AsReadOnlySpan<float>()), $"{task}: {ids} differ from diffusers'");
        }
        using Tensor final = reference.GetTensor("final_latents");
        using Tensor noise = reference.GetTensor("noise");
        using Tensor diffusers = Unpacked(final, (int)noise.Shape[2], (int)noise.Shape[3]);
        foreach (string lane in lanes)
        {
            double bound = lane == "engine" ? EngineLaneFinalLatentRelRms(task) : FinalLatentRelRms;
            double rel = RelRms(engine[$"{lane}_latents_step_{steps - 1:D2}"], diffusers);
            output.WriteLine($"{task} {lane} lane final latent relRMS {rel:E3} (bound {bound})");
            Assert.True(rel <= bound, $"{task}: {lane} lane final latent is {rel:E3} from diffusers', above {bound}");
        }
        if (lanes.Contains("dit"))
        {
            using Tensor image = reference.GetTensor("image");
            double psnr = Psnr(engine["decode_image"], image);
            output.WriteLine($"{task} decode lane PSNR {psnr:F1} dB (floor {DecodePsnrDb})");
            Assert.True(psnr >= DecodePsnrDb, $"{task}: decode lane PSNR {psnr:F1} dB, below {DecodePsnrDb}");
        }
    }

    /// <summary>diffusers' packed latent as the engine's per-step latents are kept: un-normalized with the engine VAE's own
    /// BatchNorm stats and unpacked to <c>[1, 32, 2h, 2w]</c>.</summary>
    private static Tensor Unpacked(Tensor packed, int h, int w)
    {
        using SafeTensorsLoader vae = new();
        vae.Load(ModelDownloader.TargetPath(SideModels.Flux2Vae));
        using Tensor mean = TensorCasts.EnsureF32(vae.GetTensor("bn.running_mean"));
        using Tensor var = TensorCasts.EnsureF32(vae.GetTensor("bn.running_var"));
        using CpuBackend cpu = new();
        return Flux2LatentOps.FromPackedTokens(cpu, packed, h, w, mean, var, 1e-4f, (int)packed.Shape[2] / 4, 2);
    }

    private static double RelRms(Tensor actual, Tensor expected)
    {
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        Assert.Equal(e.Length, a.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < a.Length; i++)
        {
            diff += (a[i] - (double)e[i]) * (a[i] - (double)e[i]);
            norm += (double)e[i] * e[i];
        }
        return Math.Sqrt(diff / Math.Max(norm, 1e-30));
    }

    private static double Psnr(Tensor actual, Tensor expected)
    {
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
        Assert.Equal(e.Length, a.Length);
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += (a[i] - (double)e[i]) * (a[i] - (double)e[i]);
        return 20 * Math.Log10(255.0 / Math.Max(Math.Sqrt(sum / a.Length), 1e-9));
    }

    /// <summary>The file a variable names; with <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> an unset or missing one fails here by name.</summary>
    private static string RequiredFile(string variable) =>
        Environment.GetEnvironmentVariable(variable) is { Length: > 0 } path && File.Exists(path)
            ? path
            : throw new InvalidOperationException($"{variable} must name an existing file; the real-weight check cannot run.");

    /// <summary>Side-model downloads off, and the models root from <c>OVB_PARITY_MODELS_ROOT</c> when it is set.</summary>
    /// <summary>One prompt encode with its wall time and the bytes this process read from files during it.</summary>
    private Tensor TimedEncode(Flux2EditPipeline pipeline, int slot, IrisZPrompt prompt, string label)
    {
        ulong before = ProcessReadBytes();
        Stopwatch clock = Stopwatch.StartNew();
        Tensor features = pipeline.EncodePrompt(slot, prompt);
        clock.Stop();
        ulong read = ProcessReadBytes() - before;
        output.WriteLine($"encode {label}: {clock.Elapsed.TotalSeconds:F2} s, process file reads {read / 1048576.0:F0} MiB");
        return features;
    }

    private static ulong ProcessReadBytes() =>
        OperatingSystem.IsWindows() && GetProcessIoCounters(Process.GetCurrentProcess().Handle, out IoCounters c) ? c.ReadTransferCount : 0;

    [System.Runtime.InteropServices.LibraryImport("kernel32.dll", SetLastError = true)]
    [return: System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)]
    private static partial bool GetProcessIoCounters(IntPtr process, out IoCounters counters);

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct IoCounters
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    private static IDisposable PushKnobs()
    {
        KnobProfile knobs = KnobProfile.Create("ovb-real-parity").With(EngineKnobs.SideModelAutofetch, false);
        if (long.TryParse(Environment.GetEnvironmentVariable("OVB_PARITY_HOST_COPY_MB"), out long hostCopyMb))
            knobs = knobs.With(EngineKnobs.TextEncoderHostCopyMb, hostCopyMb);
        if (Environment.GetEnvironmentVariable("OVB_PARITY_H2D_TRACE") == "1")
            knobs = knobs.With(EngineKnobs.H2dTrace, true).With(EngineKnobs.H2dTraceLimit, 4000);
        string? modelsRoot = Environment.GetEnvironmentVariable("OVB_PARITY_MODELS_ROOT");
        if (!string.IsNullOrWhiteSpace(modelsRoot))
            knobs = knobs.With(EngineKnobs.ModelsRoot, modelsRoot);
        // The DiT placement under test: vram.lowVram, as the CLI's --set would pass it.
        string? lowVram = Environment.GetEnvironmentVariable("OVB_PARITY_LOWVRAM");
        if (!string.IsNullOrWhiteSpace(lowVram))
            knobs = knobs.With(EngineKnobs.LowVram, lowVram);
        return knobs.Push();
    }

    /// <summary>Skipped when <c>OVB_PARITY_DIT</c> or <c>OVB_PARITY_REF</c> is not an existing file (or, with <see cref="Cuda"/>,
    /// no CUDA device opens); with <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it runs regardless, so a missing input fails.</summary>
    private sealed class OvbParityFactAttribute : FactAttribute
    {
        private bool _cuda;

        public OvbParityFactAttribute()
        {
            Evaluate();
        }

        /// <summary>Also skipped without a usable CUDA device.</summary>
        public bool Cuda
        {
            get => _cuda;
            set
            {
                _cuda = value;
                Evaluate();
            }
        }

        private void Evaluate()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1")
                return;
            Skip = _cuda && GpuDevices.CudaFailure is { } failure
                ? $"SKIPPED: no usable CUDA device ({failure})."
                : RealWeightsFactAttribute.MissingFileSkip(["OVB_PARITY_DIT", "OVB_PARITY_REF"]);
        }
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
