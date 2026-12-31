using System.ComponentModel;
using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Ask the engine for a generation plan without acquiring weights.</summary>
public sealed class MemoryPlanCommand : Command<MemoryPlanCommand.Settings>
{
    /// <summary>Arguments for hartsy memory plan.</summary>
    public sealed class Settings : TextSamplingCliSettings
    {
        [CommandArgument(0, "[prompt]")]
        [Description("Text for context estimation or the utterance for a Kyutai speech preview.")]
        public string? Prompt { get; init; }

        [CommandOption("-m|--model")]
        [Description("Catalog id or local path.")]
        public string Model { get; init; } = "";

        [CommandOption("--model-path")]
        [Description("Checkpoint file or folder on this machine.")]
        public string? ModelPath { get; init; }

        [CommandOption("--text-encoder")]
        [Description("Ling text encoder file for a Ming-Image preview, as in the image command.")]
        public string? TextEncoder { get; init; }

        [CommandOption("--vae")]
        [Description("Ming-Image VAE path used with --text-encoder to match a cached pipeline. The VAE peak is unknown.")]
        public string? Vae { get; init; }

        [CommandOption("-b|--backend")]
        public string Backend { get; init; } = "auto";

        [CommandOption("--modality")]
        [Description("Text (default), image, video, mesh, vision, embedding, transcribe, speech, music, livemusic or fx.")]
        public Modality Modality { get; init; } = Modality.Text;

        [CommandOption("--voice")]
        [Description("Built-in speech voice, as for speak. Omit to use the selected model's default.")]
        public string? Voice { get; init; }

        [CommandOption("--vision-mode")]
        [Description("BiRefNet operation, matting (default) or removebg. The latter also creates an RGB composite.")]
        public string? VisionMode { get; init; }

        [CommandOption("--confidence")]
        [Description("SAM 3 score threshold for matching a cached runner. Defaults to 0.25.")]
        public double? Threshold { get; init; }

        [CommandOption("--device")]
        public string? Device { get; init; }

        [CommandOption("--placement")]
        public string? Placement { get; init; }

        [CommandOption("--max-tokens")]
        public int? MaxTokens { get; init; }

        [CommandOption("--image")]
        [Description("Image to attach to the text prompt for multimodal planning.")]
        public string[] Image { get; init; } = [];

        [CommandOption("--messages-file")]
        public string? MessagesFile { get; init; }

        [CommandOption("--system")]
        public string? SystemPrompt { get; init; }

        [CommandOption("--thinking")]
        public bool? Thinking { get; init; }

        [CommandOption("--no-thinking")]
        public bool NoThinking { get; init; }

        [CommandOption("--duration")]
        [Description("Music length in seconds. Defaults to the model's recipe.")]
        public int? Duration { get; init; }

        [CommandOption("--cfg-scale")]
        [Description("Music guidance scale. Use 1 for a single decoder row.")]
        public double? CfgScale { get; init; }

        [CommandOption("--width")]
        [Description("Source image width in pixels for vision, output width for generation.")]
        public int? Width { get; init; }

        [CommandOption("--height")]
        [Description("Source image height in pixels for vision, output height for generation.")]
        public int? Height { get; init; }

        [CommandOption("--frames")]
        [Description("Temporal frame count. Use --batch for Depth Anything 3 views.")]
        public int? Frames { get; init; }

        [CommandOption("--grid")]
        [Description("Mesh grid resolution (0 uses the model default).")]
        public int? Grid { get; init; }

        [CommandOption("--init-width")]
        [Description("Initial image width for Wan image-to-video planning.")]
        public int? InitWidth { get; init; }

        [CommandOption("--init-height")]
        [Description("Initial image height for Wan image-to-video planning.")]
        public int? InitHeight { get; init; }

        [CommandOption("--video-resolution")]
        [Description("Wan initial frame sizing, e.g. Image or Model Preferred. Defaults to preserving image aspect.")]
        public string? VideoResolution { get; init; }

        [CommandOption("--swap-model")]
        [Description("The low-noise Wan expert used by the video request.")]
        public string? SwapModel { get; init; }

        [CommandOption("--batch")]
        [Description("Batch size. For Depth Anything 3, the number of equal-sized views processed together.")]
        public int Batch { get; init; } = 1;

        [CommandOption("--verbose")]
        [Description("Show per-device ranges and planned host and expert memory.")]
        public bool Verbose { get; init; }

        [CommandOption("--json")]
        [Description("Emit all planner fields as JSON.")]
        public bool Json { get; init; }

        /// <summary>Build the same request shape used by generation, preserving unknown context when no prompt is supplied.</summary>
        internal MemoryEstimateRequest Estimate(bool returnsSvg = false) => Estimate(out _, returnsSvg);

        /// <summary>Keep loader budgets on the host, without manufacturing a prompt for a budget-only preview.</summary>
        internal MemoryEstimateRequest Estimate(out EngineOptions? options, bool returnsSvg = false)
        {
            if (TextStreamingBudget is not null && Modality != Modality.Text)
                throw new ArgumentException("--text-streaming-budget requires a text preview.");
            if (Modality is not (Modality.Text or Modality.Image or Modality.Video or Modality.Mesh or Modality.Vision
                or Modality.Embedding or Modality.Transcribe or Modality.Music or Modality.LiveMusic or Modality.Speech or Modality.Fx))
                throw new ArgumentException($"Memory previews are unavailable for {Modality}.");
            if (Voice is not null && Modality != Modality.Speech)
                throw new ArgumentException("--voice requires a speech preview.");
            Engine.Requests.VisionMode? vision = VisionMode is null ? null : GenerationDispatch.ParseVisionMode(VisionMode);
            if (vision is not null && (Modality != Modality.Vision ||
                vision is not (Engine.Requests.VisionMode.Matting or Engine.Requests.VisionMode.BackgroundRemoval)))
                throw new ArgumentException("--vision-mode requires a BiRefNet vision preview with matting or removebg.");
            if (Modality == Modality.Speech && ModelPath is not null)
                throw new ArgumentException("Speech previews use a catalog selector. Omit --model-path.");
            if (Modality == Modality.Transcribe && ModelPath is not null)
                throw new ArgumentException("Transcription uses a catalog selector such as whisper:tiny. Omit the checkpoint path.");
            if (Modality is Modality.Image or Modality.Video or Modality.Vision && (Width is null || Height is null))
                throw new ArgumentException("Image, video and vision previews require --width and --height.");
            if (TextEncoder is not null && (Modality != Modality.Image || string.IsNullOrWhiteSpace(TextEncoder)))
                throw new ArgumentException("--text-encoder requires a Ming-Image preview and a Ling text encoder path.");
            if (Vae is not null && (TextEncoder is null || string.IsNullOrWhiteSpace(Vae)))
                throw new ArgumentException("--vae requires --text-encoder and a Ming-Image VAE path.");
            if (SwapModel is not null && (Modality != Modality.Video || string.IsNullOrWhiteSpace(SwapModel)))
                throw new ArgumentException("--swap-model requires a video preview and a low-noise model path.");
            if (Grid is not null && (Modality != Modality.Mesh || Grid < 0))
                throw new ArgumentException("--grid requires a mesh preview and a nonnegative resolution.");
            if (Width is <= 0 || Height is <= 0 || Frames is <= 0 || Batch <= 0)
                throw new ArgumentException("Preview dimensions and batch must be positive.");
            options = MemoryOptions();
            MemoryPolicy? policy = options?.Memory;
            if (Prefetch is not null && Modality is not (Modality.Text or Modality.Image or Modality.Video))
                throw new ArgumentException("Only text, image and video support --prefetch.");
            TextRequest? text = null;
            bool hasInput = (Prompt is not null && Modality != Modality.Speech) || Image.Length > 0 || MessagesFile is not null;
            if (hasInput || MaxTokens is not null || Device is not null || Placement is not null || CacheWeightCasts is not null
                || Thinking is not null || NoThinking || SystemPrompt is not null || HasSamplingOptions)
            {
                if (Modality != Modality.Text) throw new ArgumentException("Only text accepts conversation, sampling and text placement options.");
                if (NoThinking && Thinking.HasValue) throw new ArgumentException("Choose either --thinking or --no-thinking.");
                if (Image.Length > 0 && MessagesFile is not null) throw new ArgumentException("Use --image or --messages-file separately.");
                ParamState parameters = new(Modality.Text) { Memory = policy };
                PutCastPreference(parameters);
                PutSampling(parameters);
                if (Image.Length > 0) parameters.Put("image", string.Join('\n', Image));
                if (Device is not null) parameters.Put("device", Device);
                if (Placement is not null) parameters.Put("placement", Placement);
                if (SystemPrompt is not null) parameters.Put("system", SystemPrompt);
                if (MessagesFile is not null) parameters.Put("messages-file", MessagesFile);
                if (NoThinking || Thinking.HasValue) parameters.Put("thinking", (Thinking ?? false).ToString());
                if (MaxTokens is int count)
                {
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
                    parameters.Put("max-tokens", count.ToString(System.Globalization.CultureInfo.InvariantCulture));
                }
                text = GenerationDispatch.BuildTextRequest(parameters, Prompt ?? "", returnsSvg);
                if (!hasInput) text = text with { Messages = [] };
            }
            return new MemoryEstimateRequest(Width ?? 1, Height ?? 1, Frames, Batch)
            {
                Text = text,
                Components = TextEncoder is null ? null : new ComponentOverrides { Ling = TextEncoder, Vae = Vae },
                Memory = policy,
                Voice = Voice,
                SpeechText = Modality == Modality.Speech ? Prompt : null,
                VisionMode = vision,
                Threshold = Threshold,
                Duration = Duration,
                CfgScale = CfgScale,
                GridResolution = Grid ?? 0,
                VideoSwapModel = SwapModel,
                VideoInput = VideoInputGeometry.Create(Modality, InitWidth, InitHeight, VideoResolution),
            };
        }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireModelOrPath(settings.Model, settings.ModelPath, "--model", "--model-path", out int exitCode))
            return exitCode;
        using CancellationTokenSource cancel = new();
        using IDisposable binding = CommandRunner.BindCancelKey(cancel);
        try
        {
            ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, settings.Modality);
            MemoryEstimateRequest request = settings.Estimate(out EngineOptions? options,
                settings.Modality == Modality.Text && TextService.ReturnsSvg(spec.LocalPath));
            using InferenceEngine engine = new(settings.Backend, options);
            MemoryFit fit = engine.MemoryEstimation.AssessAsync(spec, request, cancel.Token).GetAwaiter().GetResult();
            Console.WriteLine(settings.Json ? JsonSerializer.Serialize(fit, MemoryJsonContext.Default.MemoryFit) : $"{fit.Verdict}: {fit.Reason}");
            if (settings.Verbose && !settings.Json)
            {
                if (fit.Placement is TextPlacement placement) Describe(placement);
                if (fit.Audio is { } audio)
                    foreach (string line in DescribeAudio(audio)) Console.WriteLine(line);
                if (fit.Host?.Music is { } music) Console.WriteLine(DescribeMusic(music));
                if (fit.Host is { Vision: not null } host)
                    foreach (string line in DescribeVision(host)) Console.WriteLine(line);
            }
            return fit.Verdict switch
            {
                MemoryFitVerdict.Infeasible => 2,
                MemoryFitVerdict.Unknown => 3,
                _ => 0,
            };
        }
        catch (OperationCanceledException)
        {
            return 130;
        }
        catch (Exception ex)
        {
            return CliErrors.Report(ex, settings.Modality);
        }
    }

    /// <summary>Show the known audio allocations without treating a mapping as a private copy.</summary>
    internal static IEnumerable<string> DescribeAudio(AudioMemoryPlan audio)
    {
        string state = audio.Cached ? "Cached" : "Cold";
        yield return $"{state} audio on {audio.Device} needs {Size(audio.RequiredHostBytes)} additional private RAM. "
            + $"Available RAM is {Size(audio.AvailableHostBytes)} and available commit is {Size(audio.AvailableCommitBytes)}.";
        yield return $"Cold weights use {Size(audio.ColdMappedBytes)} mapped and {Size(audio.MaterializedBytes)} private. "
            + $"The temporary source buffer uses {Size(audio.SourceBufferBytes)}.";
        if (!audio.Cached && audio.LoadScratchBytes > 0)
            yield return $"Weight conversion uses {Size(audio.LoadScratchBytes)} of scratch space before decoding.";
        if (audio.ReclaimableHostBytes > 0)
            yield return $"Idle audio models hold an estimated {Size(audio.ReclaimableHostBytes)} of private RAM, excluded from free memory.";
        if (audio.FirstFrameHostBytes > 0 || audio.FirstFrameDeviceBytes > 0)
        {
            yield return $"The open stream retains {Size(audio.ForwardWorkspaceBytes)} of private state.";
            if (audio.FirstFrameHostBytes > 0)
                yield return $"First frame state needs {Size(audio.FirstFrameHostBytes)} more RAM.";
            if (audio.FirstFrameDeviceBytes > 0)
                yield return $"First frame state needs {Size(audio.FirstFrameDeviceBytes)} on {audio.Device}, "
                    + "including device history headroom already checked at open.";
        }
        else if (audio.ForwardWorkspaceBytes > 0)
            yield return $"Known forward workspace needs {Size(audio.ForwardWorkspaceBytes)} per call.";
        if (audio.VoiceBytes > 0) yield return $"The selected voice needs {Size(audio.VoiceBytes)} of additional RAM.";
        if (audio.SpeechFrames is int frames) yield return $"The speech schedule allows up to {frames} frames.";
        if (audio.DecodeCacheBytes > 0) yield return $"One decode window uses {Size(audio.DecodeCacheBytes)}.";
        if (audio.DevicePeakUnknown && audio.RequiredDeviceBytes > 0)
            yield return $"Opening on {audio.Device} targets {Size(audio.RequiredDeviceBytes)} of {Size(audio.AvailableDeviceBytes)} available. "
                + $"This includes {Size(audio.ReservedDeviceBytes)} of history headroom. The full device peak is unknown.";
        else if (audio.DevicePeakUnknown)
            yield return $"Device weights and workspace on {audio.Device} are unknown.";
        else if (audio.Device != "cpu")
            yield return $"Device target needs {Size(audio.RequiredDeviceBytes)} including {Size(audio.ReservedDeviceBytes)} reserve. "
                + $"Available device memory is {Size(audio.AvailableDeviceBytes)}.";
    }

    internal static string DescribeMusic(MusicWorkspaceBudget music) =>
        $"{music.Phase} needs at least {Size(music.RequiredBytes)} of additional RAM "
        + $"including {Size(music.WorkspaceBytes)} for {music.Batch} decoder rows of {music.Capacity} positions"
        + (music.Cached ? " with resident weights" : " on a cold load")
        + (music.AssumedDefaults ? " (recipe defaults assumed)." : ".");

    private static void Describe(TextPlacement plan)
    {
        Console.WriteLine($"Placement: {plan.Mode} on {plan.DeviceKey}");
        foreach (TextPlacementCandidate candidate in plan.AutoCandidates)
            Console.WriteLine(DescribeCandidate(candidate));
        if (plan.UploadRetryReason is string retry) Console.WriteLine(retry);
        foreach (TextDeviceBudget budget in plan.DeviceBudgets ?? [])
            Console.WriteLine($"{budget.Device} needs {Size(budget.RequiredBytes)} including {Size(budget.ReserveBytes)} reserve, {Size(budget.AvailableBytes)} available");
        if (plan.ContextTokens is int tokens)
            Console.WriteLine($"Context: {tokens} tokens{(plan.AssumedContext ? " (assumed)" : "")}");
        if (plan.KvCacheType is string type) Console.WriteLine($"KV cache uses {type} storage");
        if (plan.CommitAvailableBytes is long commit)
            Console.WriteLine($"System commit needs {Size(plan.CommitBytes)}, {Size(commit)} available");
        if (plan.SharesHostMemory)
            Console.WriteLine("The GPU uses shared RAM. The host peak includes device allocations.");
        if (plan.HostRequiredBytes is long bytes)
            Console.WriteLine($"Host peak: {Size(bytes)} during {plan.HostPeakPhase}, {Size(plan.HostAvailableBytes)} available");
        if (plan.ExpertBudgetBytes > 0 || plan.ExpertHostBudgetBytes > 0 || plan.MappedRunHostBytes.HasValue)
        {
            Console.WriteLine(DescribeExpertBudget(plan));
            if (plan.ExpertUploadBytes > 0)
                Console.WriteLine($"Temporary expert uploads add {Size(plan.ExpertUploadBytes)} at peak");
            Console.WriteLine($"CPU experts: {plan.CpuExperts}, storage-backed: {plan.StorageBacked}");
        }
        if (plan.CacheWeightCasts is bool retain)
        {
            Console.WriteLine(retain ? "Keep converted CUDA weights" : "Convert CUDA weights on demand");
            foreach (TextDeviceBudget device in plan.DeviceBudgets ?? [])
                if (device.WeightCastBytes > 0)
                    Console.WriteLine($"{device.Device} conversion cache up to {Size(device.WeightCastBytes)}");
        }
        foreach (LlmStagePlan stage in plan.Stages ?? [])
            Console.WriteLine($"{stage.Device}: layers [{stage.StartLayer}, {stage.EndLayer})");
    }

    internal static string DescribeExpertBudget(TextPlacement plan)
    {
        string budget = $"Expert cache limits are {Size(plan.ExpertBudgetBytes)} in VRAM and {Size(plan.ExpertHostBudgetBytes)} for host copies.";
        return plan.MappedRunHostBytes is long window
            ? $"{budget} The host forecast includes {Size(window)} for mapped reads and scratch. The OS can reclaim file pages."
            : budget;
    }

    internal static string DescribeCandidate(TextPlacementCandidate candidate)
    {
        string status = candidate.TelemetryMissing ? "unverified" : candidate.Feasible ? "feasible" : "rejected";
        string summary = $"Auto checked {candidate.Primary} for {candidate.Mode} on {candidate.DeviceKey} ({status}). {candidate.Reason}";
        if (candidate.KvCacheType is string type) summary += $" KV cache uses {type} storage.";
        if (candidate.Feasible && !candidate.TelemetryMissing) return summary;
        if (candidate.DeviceBudgets is { Count: > 1 } stages)
        {
            foreach (TextDeviceBudget stage in stages)
                summary += $" {stage.Device} needs {Size(stage.RequiredBytes)} including {Size(stage.ReserveBytes)} reserve, {Size(stage.AvailableBytes)} available.";
        }
        if (candidate.HostRequiredBytes is long host)
        {
            string phase = candidate.HostPeakPhase is string name ? $" during {name}" : "";
            summary += $" The plan needs {Size(host)} of RAM{phase}. Available RAM is {Size(candidate.HostAvailableBytes)}.";
        }
        if (candidate.CommitBytes is long commit)
            summary += $" Commit needs {Size(commit)}. Available commit is {Size(candidate.CommitAvailableBytes)}.";
        return summary;
    }

    /// <summary>Load and generation are separate phases. The requested minimum already includes any cold copies.</summary>
    internal static IEnumerable<string> DescribeVision(HostMemoryFit host)
    {
        if (host.ImageEmbedding is { } image)
        {
            string source = image.Cached ? "Cache reuse" : "Cold load";
            yield return $"{source} processes one {image.ImageSize} × {image.ImageSize} image with {image.Tokens} tokens.";
            yield return $"Peak {image.PeakPhase} requires {Size(image.RequiredBytes)} additional RAM. "
                + $"Available RAM is {Size(image.AvailableBytes)} after a {Size(image.ReserveBytes)} reserve.";
            yield return $"Embedding requires {Size(image.CommitBytes)} additional commit. Available commit is {Size(image.CommitAvailableBytes)}.";
            yield break;
        }
        if (host.Vision is not { } work) yield break;
        yield return $"Vision processes {work.Views} {(work.Views == 1 ? "view" : "views")} at {work.ProcessedWidth} × {work.ProcessedHeight} pixels each.";
        if (host.Load is { } load)
        {
            string state = load.Cached ? "Cache reuse" : "Cold load";
            yield return $"{state} needs {Size(load.RequiredBytes)} additional RAM and {Size(load.CommitBytes)} additional commit.";
            yield return $"Available RAM is {Size(load.AvailableBytes)} after a {Size(load.ReserveBytes)} reserve. Available commit is {Size(load.CommitAvailableBytes)}.";
            if (load.PendingBytes > 0 || load.PendingCommitBytes > 0)
                yield return $"Pending reservations already deducted {Size(load.PendingBytes)} RAM and {Size(load.PendingCommitBytes)} commit.";
        }
        yield return $"The minimum for {work.Phase} is {Size(work.RequiredBytes)}, including {Size(work.WorkspaceBytes)} of workspace.";
        yield return $"Decoder minimum {Size(work.DecoderBytes)}, simultaneous tensors {Size(work.TensorBytes)}, source-size output {Size(work.OutputBytes)}.";
    }

    /// <summary>Host and device availability use the same binary units.</summary>
    internal static string Size(long? bytes) => bytes switch
    {
        null => "unknown",
        >= (1L << 30) => $"{bytes.Value / (double)(1L << 30):F2} GiB",
        >= (1L << 20) => $"{bytes.Value / (double)(1L << 20):F2} MiB",
        >= (1L << 10) => $"{bytes.Value / 1024.0:F2} KiB",
        _ => $"{bytes.Value} B",
    };
}

/// <summary>Wire shape for memory diagnostics.</summary>
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, UseStringEnumConverter = true, WriteIndented = true)]
[JsonSerializable(typeof(MemoryFit))]
[JsonSerializable(typeof(MemoryDeviceInventory))]
internal sealed partial class MemoryJsonContext : JsonSerializerContext;
