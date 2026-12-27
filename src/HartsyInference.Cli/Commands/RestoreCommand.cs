using System.ComponentModel;
using System.Globalization;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Restores a degraded video or image with SeedVR2, saving PNG frames plus an MP4 for video input; the target is an AREA (--width × --height) since SeedVR2 has no scale factor.</summary>
public sealed class RestoreCommand : Command<RestoreCommand.Settings>
{
    /// <summary>Options for <c>hartsy restore</c>.</summary>
    public sealed class Settings : DeviceMemoryCliSettings
    {
        /// <summary>Allow CPU execution for this restore.</summary>
        [CommandOption("--cpu-compute")]
        [Description("Allow CPU execution (auto, on or off).")]
        public string? CpuCompute { get; init; }

        /// <summary>Allow an automatic CPU fallback.</summary>
        [CommandOption("--cpu-fallback")]
        [Description("Allow Auto to fall back to CPU (auto, on or off).")]
        public string? CpuFallback { get; init; }

        /// <summary>Whether SeedVR2 may stream denoiser blocks.</summary>
        [CommandOption("--cpu-offload")]
        [Description("Allow host weight staging (auto, on or off). GPU restore requires staging.")]
        public string? CpuOffload { get; init; }

        /// <summary>Whether the model may reread mapped weights.</summary>
        [CommandOption("--storage-offload")]
        [Description("Allow storage reads (auto or on). SeedVR2 cannot guarantee a fully resident mapping.")]
        public string? StorageOffload { get; init; }

        /// <summary>Maximum host memory a verified placement may consume.</summary>
        [CommandOption("--ram-limit")]
        [Description("Maximum host memory. SeedVR2 refuses hard limits until its full peak is profiled.")]
        public string? RamLimit { get; init; }

        /// <summary>Host memory to leave available.</summary>
        [CommandOption("--ram-reserve")]
        [Description("Host reserve. SeedVR2 refuses reserves until its full peak is profiled.")]
        public string? RamReserve { get; init; }

        internal MemoryPolicy? Policy()
        {
            MemoryPolicy memory = DevicePolicy() with
            {
                CpuCompute = CpuCompute,
                CpuFallback = CpuFallback,
                CpuOffload = CpuOffload,
                StorageOffload = StorageOffload,
                RamLimit = RamLimit,
                RamReserve = RamReserve,
            };
            return memory == new MemoryPolicy() ? null : memory;
        }

        /// <summary>Path to the video or image to restore.</summary>
        [CommandArgument(0, "<input>")]
        [Description("Path to the video (mp4/avi/…) or image (png/jpg/bmp) to restore.")]
        public string Input { get; init; } = "";

        /// <summary>Model id or path.</summary>
        [CommandOption("-m|--model")]
        [Description("Catalog model id (seedvr2-3b, seedvr2-7b) or a local path.")]
        public string Model { get; init; } = "seedvr2-3b";

        /// <summary>Explicit checkpoint path override.</summary>
        [CommandOption("--model-path")]
        [Description("Local DiT (.pth, .pt or .safetensors). Place the VAE and pos_emb.pt beside it or in their catalog folders.")]
        public string? ModelPath { get; init; }

        /// <summary>Target-area width; default 1280.</summary>
        [CommandOption("--width")]
        [Description("Target-area width (default 1280). With --height defines an AREA — aspect is preserved.")]
        public int? Width { get; init; }

        /// <summary>Target-area height; default 720.</summary>
        [CommandOption("--height")]
        [Description("Target-area height (default 720).")]
        public int? Height { get; init; }

        /// <summary>Scale sugar over the area knob.</summary>
        [CommandOption("--scale")]
        [Description("Compute the target area as input-area × scale². Mutually exclusive with --width/--height.")]
        public float? Scale { get; init; }

        /// <summary>Frames per chunk.</summary>
        [CommandOption("--clip-frames")]
        [Description("Frames per processing chunk (default 25; rounded to the (n-1)%4==0 contract). Lower on tight VRAM.")]
        public int? ClipFrames { get; init; }

        /// <summary>Chunk overlap.</summary>
        [CommandOption("--overlap")]
        [Description("Frame overlap between chunks, cross-faded (default 4).")]
        public int? Overlap { get; init; }

        /// <summary>Wavelet transplant weight.</summary>
        [CommandOption("--strength")]
        [Description("Restoration strength 0..1 (default 1.0 = pure model output; lower keeps input low frequencies — guards oversharpening).")]
        public float? Strength { get; init; }

        /// <summary>Output fps override.</summary>
        [CommandOption("--fps")]
        [Description("MP4 output fps; defaults to the source rate.")]
        public double? Fps { get; init; }

        /// <summary>RNG seed; negative uses the reference default.</summary>
        [CommandOption("--seed")]
        [Description("RNG seed; negative uses the model default (666).")]
        public int Seed { get; init; } = -1;

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Directory to save output to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save frames/MP4 (defaults to the output root).")]
        public string? Output { get; init; }

        /// <summary>Per-run VRAM posture.</summary>
        [CommandOption("--vram-mode")]
        [Description("VRAM posture for THIS run: Performance (keep the DiT resident, fail rather than stream), Auto, Balanced, Aggressive (always stream) or Maximum (also packs the DiT to Q8_0). Unset follows the engine default.")]
        public string? VramMode { get; init; }

        /// <summary>Device the restore runs on, when it should not share the engine's card.</summary>
        [CommandOption("--restore-device")]
        [Description("Device for the SeedVR2 restore, such as cuda:1, to run it on a different card from the engine's own. Unset runs it on the engine's device.")]
        public string? RestoreDevice { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Input, "An input video or image path is required.", out int exitCode))
            return exitCode;
        if (settings.Scale is not null && (settings.Width is not null || settings.Height is not null))
        {
            Spectre.Console.AnsiConsole.MarkupLine("[red]--scale is mutually exclusive with --width/--height.[/]");
            return 1;
        }

        ParamState parameters = new ParamState(Modality.Restore)
        {
            Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output, Memory = settings.Policy(),
        };
        (int? width, int? height) = ResolveArea(settings);
        parameters.PutIfSet("width", width);
        parameters.PutIfSet("height", height);
        parameters.PutIfSet("clip-frames", settings.ClipFrames);
        parameters.PutIfSet("overlap", settings.Overlap);
        parameters.PutIfSet("strength", settings.Strength);
        parameters.PutIfSet("fps", settings.Fps);
        parameters.PutIfSet("vram-mode", settings.VramMode);
        parameters.PutIfSet("restore-device", settings.RestoreDevice);
        parameters.Put("seed", settings.Seed.ToString(CultureInfo.InvariantCulture));

        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Restore);
        string label = CommandRunner.ResolveLabel(spec, settings.Model);

        return CommandRunner.Run(Modality.Restore, spec, settings.Input, parameters, settings.Backend,
            settings.Quiet, settings.Output, label, showResponseRule: false,
            engineOptions: parameters.Memory is null || !string.IsNullOrWhiteSpace(settings.RestoreDevice)
                ? null : new EngineOptions { Memory = parameters.Memory });
    }

    private static (int? Width, int? Height) ResolveArea(Settings settings)
    {
        if (settings.Scale is not { } scale)
            return (settings.Width, settings.Height);
        string path = settings.Input.Trim().Trim('"');
        (int w, int h) = MediaProbe.Dimensions(path);
        return ((int)Math.Round(w * scale), (int)Math.Round(h * scale));
    }
}
