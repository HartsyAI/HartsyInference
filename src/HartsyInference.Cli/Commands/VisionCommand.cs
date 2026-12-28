using System.ComponentModel;
using System.Globalization;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Vision;
using HartsyInference.ModelAssets.Checkpoints;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Runs a vision operation chosen by the model id or the requested mode.</summary>
public sealed class VisionCommand : Command<VisionCommand.Settings>
{
    /// <summary>Options for <c>hartsy vision</c>.</summary>
    public sealed class Settings : DeviceMemoryCliSettings
    {
        /// <summary>Allow the model to run on the CPU.</summary>
        [CommandOption("--cpu-compute")]
        [Description("Allow CPU model execution (auto, on or off).")]
        public string? CpuCompute { get; init; }

        /// <summary>Allow automatic selection to fall back to CPU.</summary>
        [CommandOption("--cpu-fallback")]
        [Description("Allow automatic fallback to CPU (auto, on or off).")]
        public string? CpuFallback { get; init; }

        /// <summary>Maximum planned host memory for a profiled vision model.</summary>
        [CommandOption("--ram-limit")]
        [Description("Maximum planned host memory, e.g. 24GiB. Requires a memory profile for the model.")]
        public string? RamLimit { get; init; }

        /// <summary>Host memory to keep free during a profiled vision operation.</summary>
        [CommandOption("--ram-reserve")]
        [Description("Leave this much host memory free, e.g. 4GiB. Requires a memory profile for the model.")]
        public string? RamReserve { get; init; }

        /// <summary>Retention after the image or sequence finishes.</summary>
        [CommandOption("--retention")]
        [Description("Model retention after the request (auto, keep or unload). Unload requires loader support.")]
        public string? Retention { get; init; }

        internal MemoryPolicy? Policy()
        {
            MemoryPolicy memory = DevicePolicy() with
            {
                CpuCompute = CpuCompute,
                CpuFallback = CpuFallback,
                RamLimit = RamLimit,
                RamReserve = RamReserve,
                Retention = Retention,
            };
            return memory == new MemoryPolicy() ? null : memory;
        }

        /// <summary>Path to the input image, or a folder of images for frame and multi-view modes.</summary>
        [CommandArgument(0, "<image>")]
        [Description("Path to the input image, or a folder of .png/.bmp images (sorted by name): the frames for track/interpolate (and metric-depth with --fps), or the views for multi-view depth/metric-depth/geometry.")]
        public string Image { get; init; } = "";

        /// <summary>Model id for the requested vision operation.</summary>
        [CommandOption("-m|--model")]
        [Description("Model id: clip (embed), dinov2 / dinov3-vitl16 (image-only embed), yolo8 / yolo11 (detect), "
            + "depthpro2-s / -b / -l / -h (metric depth; research-only weights), da3-s / da3-b "
            + "(Depth Anything 3 relative depth and camera pose; a folder of images is one scene), da3-mono-l / da3-metric-l "
            + "(Depth Anything 3 single-image depth with a sky mask; the metric one needs --focal-px for metres), "
            + "or birefnet and its other checkpoints, such as birefnet-matting, birefnet-lite and birefnet-v2-dis5k (foreground matte).")]
        public string Model { get; init; } = "clip";

        /// <summary>Path to the model .safetensors.</summary>
        [CommandOption("--model-path")]
        [Description("Path to the model checkpoint, including sam3.pt for text-grounded segmentation on CPU.")]
        public string? ModelPath { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Detection confidence threshold.</summary>
        [CommandOption("-c|--confidence")]
        [Description("Detection or instance confidence threshold, including SAM 3 (default 0.25).")]
        public float Confidence { get; init; } = 0.25f;

        /// <summary>Vision operation; inferred from the model id when omitted.</summary>
        [CommandOption("--mode")]
        [Description("Operation: embed, detect, segment, instance (Open Vision Banana: one mask per instance of the -p phrase), depth, edge, lineart, normal, segmap, removebg, upscale, metric-depth, geometry, pose, matting, face, intrinsic, track, or interpolate. Inferred from the model id when omitted. Structured results write .npy arrays, PNG previews and a result.json.")]
        public string? Mode { get; init; }

        /// <summary>Frame modes: the input folder's frame rate.</summary>
        [CommandOption("--fps")]
        [Description("track/interpolate/metric-depth: the input frames' rate (frame i is at i / fps seconds). For metric-depth it makes a folder a video instead of views of one scene.")]
        public double? Fps { get; init; }

        /// <summary>Video metric depth: frames attended together.</summary>
        [CommandOption("--window")]
        [Description("metric-depth video only: frames attended together, the clip length (buffered) or the cached frames with the current one (unbuffered). Default 16.")]
        public int? Window { get; init; }

        /// <summary>Video metric depth: frames shared by consecutive buffered clips.</summary>
        [CommandOption("--overlap")]
        [Description("metric-depth video only, buffered: frames shared by consecutive clips, cross-faded (default 4, below --window).")]
        public int? Overlap { get; init; }

        /// <summary>Video metric depth: predict each frame from itself and earlier frames only.</summary>
        [CommandOption("--unbuffered")]
        [Description("metric-depth video only: predict each frame as it arrives from itself and the frames before it (a key/value cache), instead of overlapping clips that also see later frames.")]
        public bool Unbuffered { get; init; }

        /// <summary>Interpolate: output frames per input interval.</summary>
        [CommandOption("--factor")]
        [Description("interpolate: output frames per input interval (2 doubles the rate). Use this or --target-fps.")]
        public int? Factor { get; init; }

        /// <summary>Interpolate: the output frame rate.</summary>
        [CommandOption("--target-fps")]
        [Description("interpolate: the output frame rate, above the input rate. Use this or --factor.")]
        public double? TargetFps { get; init; }

        /// <summary>Upscale only: fit the result to this width (see <see cref="Height"/>).</summary>
        [CommandOption("--width")]
        [Description("Upscale only: output width to fit to. Omit both sizes to enlarge by the model's own factor.")]
        public int? Width { get; init; }

        /// <summary>Upscale only: fit the result to this height.</summary>
        [CommandOption("--height")]
        [Description("Upscale only: output height to fit to (derived from --width and the source aspect when omitted).")]
        public int? Height { get; init; }

        /// <summary>RMBG 3.0 removebg and matting: the seed of the starting noise.</summary>
        [CommandOption("--seed")]
        [Description("RMBG 3.0 removebg and matting only: the seed of the model's starting noise, drawn as torch's CUDA generator draws it (default 0, the model card's value). The matte of an ambiguous photo can change with the seed.")]
        public int? Seed { get; init; }

        /// <summary>Metric depth: the camera's focal length in pixels.</summary>
        [CommandOption("--focal-px")]
        [Description("metric-depth only: the camera's focal length in pixels (shared by every view of a folder). Omit it to estimate it (Depth Pro 2's focal estimator); Depth Anything 3 metric large (da3-metric-l) has no estimator and needs it.")]
        public double? FocalPx { get; init; }

        /// <summary>Text query for open-vocabulary detect/segment (Grounding DINO, CLIPSeg).</summary>
        [CommandOption("-p|--prompt")]
        [Description("Text query for open-vocabulary detect/segment (e.g. \"a fox\"). Required for sam3.")]
        public string? Prompt { get; init; }

        /// <summary>Directory to save the result text to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save the result (.txt).")]
        public string? Output { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output; print only the result.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Image, "An input image path is required.", out int exitCode))
            return exitCode;

        if (!CommandRunner.RequireModelOrPath(settings.Model, settings.ModelPath, "-m", "--model-path", out exitCode))
            return exitCode;

        // A Depth Pro 2 file named by --model-path alone (-m left at its clip default) is a metric-depth request, found by its own tensors.
        string model = settings.Model;
        if (model.Equals("clip", StringComparison.OrdinalIgnoreCase)
            && string.Equals(Path.GetFileName(settings.ModelPath), "sam3.pt", StringComparison.OrdinalIgnoreCase))
            model = "sam3";
        bool sam3 = model.Equals("sam3", StringComparison.OrdinalIgnoreCase);
        bool depthPro2File = !sam3 && !model.Contains("depthpro2", StringComparison.OrdinalIgnoreCase) && IsDepthPro2File(settings.ModelPath);
        if (depthPro2File && string.Equals(model, "clip", StringComparison.OrdinalIgnoreCase))
            model = settings.ModelPath!;
        // A Depth Anything 3 file named by --model-path alone is a depth request, found by its own tensors.
        bool da3File = !sam3 && !depthPro2File && !model.Contains("da3", StringComparison.OrdinalIgnoreCase)
            && IsDepthAnything3File(settings.ModelPath);
        if (da3File && string.Equals(model, "clip", StringComparison.OrdinalIgnoreCase))
            model = settings.ModelPath!;
        ModelSpec spec = ModelResolver.Resolve(model, settings.ModelPath, Modality.Vision);
        ParamState parameters = new(Modality.Vision)
        {
            Backend = settings.Backend, Model = model, OutputDir = settings.Output, Memory = settings.Policy(),
        };
        parameters.Put("confidence", settings.Confidence.ToString(CultureInfo.InvariantCulture));
        parameters.Put("mode", settings.Mode ?? (depthPro2File ? "metric-depth" : da3File ? "depth" : InferMode(model, spec)));
        if (!string.IsNullOrWhiteSpace(settings.Prompt))
        {
            parameters.Put("query", settings.Prompt);
        }
        if (settings.Width is int width)
        {
            parameters.Put("width", width.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.Height is int height)
        {
            parameters.Put("height", height.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.Fps is double fps)
        {
            parameters.Put("fps", fps.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.Factor is int factor)
        {
            parameters.Put("factor", factor.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.TargetFps is double targetFps)
        {
            parameters.Put("target-fps", targetFps.ToString(CultureInfo.InvariantCulture));
        }
        parameters.PutIfSet("seed", settings.Seed);
        if (settings.FocalPx is double focalPx)
        {
            parameters.Put("focal-px", focalPx.ToString("R", CultureInfo.InvariantCulture));
        }
        if (settings.Window is int window)
        {
            parameters.Put("window", window.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.Overlap is int overlap)
        {
            parameters.Put("overlap", overlap.ToString(CultureInfo.InvariantCulture));
        }
        if (settings.Unbuffered)
        {
            parameters.Put("unbuffered", "true");
        }

        string label = CommandRunner.ResolveLabel(spec, model);

        return CommandRunner.Run(Modality.Vision, spec, settings.Image, parameters, settings.Backend, settings.Quiet,
            settings.Output, label, showResponseRule: false,
            engineOptions: parameters.Memory is MemoryPolicy memory ? new EngineOptions { Memory = memory } : null);
    }

    /// <summary>True when <paramref name="path"/> is an existing file whose tensors are a Depth Pro 2 depth network.</summary>
    internal static bool IsDepthPro2File(string? path) =>
        !string.IsNullOrWhiteSpace(path) && File.Exists(path) && DepthPro2Variants.IsDepthPro2(CheckpointProbe.Read(path));

    /// <summary>True when <paramref name="path"/> is an existing file whose tensors are a Depth Anything 3 network (any-view, or a single-view large that runs as the mono model).</summary>
    internal static bool IsDepthAnything3File(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return false;
        CheckpointProbe probe = CheckpointProbe.Read(path);
        return Da3Checkpoints.IsAnyViewDepthAnything3(probe) || Da3Checkpoints.IsSingleViewDepthAnything3(probe);
    }

    /// <summary>Picks the operation a model id implies: detect, segment, embed, or one of the single-image annotator modes.</summary>
    internal static string InferMode(string model, ModelSpec? spec = null)
    {
        // An unlabelled local path can contain a detector name, e.g. Paint's standalone dino/model.safetensors.
        if (spec is { Catalog: null } && VisionService.IsDinoImageEncoder(spec)) return "embed";
        string id = model.ToLowerInvariant();
        if (id.Contains("depthpro2") || id.Contains("depth-pro-2"))
        {
            return "metric-depth";
        }
        if (id == "da3-metric-l")
        {
            return "metric-depth";   // the metric model's point is metres; --mode depth gives its canonical depth
        }
        if (id.StartsWith("da3", StringComparison.Ordinal) || id.Contains("depth-anything-3"))
        {
            return "depth";
        }
        if (id.Contains("open-vision-banana"))
        {
            return "segment";
        }
        if (id.Contains("dinov2") || id.Contains("dinov3"))
        {
            return "embed";
        }
        if (id.Contains("clipseg") || id.Contains("sam"))
        {
            return "segment";
        }
        if (id.Contains("yolo") || id.Contains("rtdetr") || id.Contains("rt-detr")
            || (id.Contains("dino") && !id.StartsWith("dinov", StringComparison.Ordinal)))
        {
            return "detect";
        }
        if (id.Contains("depth"))
        {
            return "depth";
        }
        if (id == "hed")
        {
            return "edge";
        }
        if (id.Contains("lineart"))
        {
            return "lineart";
        }
        if (id.Contains("normalbae") || id.Contains("normal-bae"))
        {
            return "normal";
        }
        if (id.Contains("upernet") || id.Contains("segmap"))
        {
            return "segmap";
        }
        if (id.StartsWith("birefnet", StringComparison.Ordinal))
        {
            return "matting";
        }
        if (id.Contains("rmbg"))
        {
            return "removebg";
        }
        if (id.Contains("esrgan") || id.Contains("upscale"))
        {
            return "upscale";
        }
        return "embed";
    }
}
