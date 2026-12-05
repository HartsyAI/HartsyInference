using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Runs a scripted Duo conversation offline: the user's timestamped turns (text or WAV) from a folder, the assistant's reply rendered chunk
/// by chunk, and the result written as frames, a soundtrack, a muxed MP4 and a per-chunk timing table. Exit codes: 0 written, 1 refused or failed
/// (also when only the MP4 mux failed: the frames and the soundtrack are written), 130 cancelled (the chunks before it are written). The model id
/// must match the release folder's stage; the recipe refuses a mismatch before the Intent loads.</summary>
public sealed class DuoCommand : Command<DuoCommand.Settings>
{
    /// <summary>Options for <c>hartsy duo</c>.</summary>
    public sealed class Settings : GpuCliSettings
    {
        /// <summary>The folder holding <c>script.json</c>.</summary>
        [CommandArgument(0, "<script>")]
        [Description("Folder with script.json: description, portrait and the user's turns "
            + "({ \"at\": s, \"text\": ... } or { \"at\": s, \"wav\": ... }).")]
        public string Script { get; init; } = "";

        [CommandOption("-m|--model")]
        [Description("Duo release: duo-v1-causal, duo-v1-2-causal (default) or duo-v1-distill.")]
        public string Model { get; init; } = "duo-v1-2-causal";

        /// <summary>The release folder; nothing is downloaded.</summary>
        [CommandOption("--model-path")]
        [Description("The release folder (realization/, codec/, intent/, intent_adapter/). Required: nothing is downloaded.")]
        public string? ModelPath { get; init; }

        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan; 'cuda:1' also pins an ordinal. Runs the Realization, and is the Intent's first stage (--gpu picks the ordinal).")]
        public string Backend { get; init; } = "auto";

        [CommandOption("--portrait")]
        [Description("The assistant's portrait (PNG or JPEG); overrides the script's.")]
        public string? Portrait { get; init; }

        [CommandOption("--description")]
        [Description("The assistant's description; overrides the script's.")]
        public string? Description { get; init; }

        [CommandOption("--width")]
        [Description("Output width, a multiple of 32 (default 576).")]
        public int? Width { get; init; }

        [CommandOption("--height")]
        [Description("Output height, a multiple of 32 (default 768).")]
        public int? Height { get; init; }

        [CommandOption("--steps")]
        [Description("Denoise steps per block, on the release's grid (default: the release's own).")]
        public int? Steps { get; init; }

        [CommandOption("--window-frames")]
        [Description("History window in frames, counting the current block (default 51; at least 34).")]
        public int WindowFrames { get; init; } = 51;

        [CommandOption("--seed")]
        [Description("Seed of the per-block noise (default 0).")]
        public long Seed { get; init; }

        [CommandOption("--intent-quant")]
        [Description("Block type for the Intent's decoder projections (q8_0, q6_k, q5_k, q4_k); default keeps BF16.")]
        public string? IntentQuant { get; init; }

        [CommandOption("--intent-quant-cache")]
        [Description("File the re-quantized Intent weights are cached in; required with --intent-quant.")]
        public string? IntentQuantCache { get; init; }

        [CommandOption("--intent-devices")]
        [Description("Devices the Intent's layers are split onto after the engine's own (-b/--gpu, its first stage), separated by ',' or '+' "
            + "(e.g. cuda:1 or cuda:1+cuda:2). Do not list the engine's own device again.")]
        public string? IntentDevices { get; init; }

        [CommandOption("--intent-split")]
        [Description("Intent layers per device, the engine's first (e.g. 30,34); default by free memory.")]
        public string? IntentSplit { get; init; }

        [CommandOption("--user-image")]
        [Description("A still of the user that the Intent sees as every chunk's video (default mid-grey); overrides the script's.")]
        public string? UserImage { get; init; }

        [CommandOption("--speech-model")]
        [Description("The recogniser's files for spoken turns; required when the script has a wav turn. Whisper: an id found under the models "
            + "root (whisper:base looks in audio/stt/openai--whisper-base) or a model folder. qwen3-asr: the release's speech folder (recognizer/ "
            + "and forced-aligner/). Nothing is downloaded.")]
        public string? SpeechModel { get; init; }

        [CommandOption("--speech-engine")]
        [Description("The recogniser for spoken turns: whisper (default) or qwen3-asr, Duo's own. Needs --speech-model.")]
        public string? SpeechEngine { get; init; }

        [CommandOption("--speech-device")]
        [Description("Where qwen3-asr runs (default: the engine's device): an ordinal of the engine's GPU kind (1), cuda:N, vulkan:N or cpu; a "
            + "second device after a comma places the forced aligner apart (0,cpu). The memory plan counts it where it sits. Whisper runs on "
            + "the engine's device.")]
        public string? SpeechDevice { get; init; }

        [CommandOption("--max-new-tokens")]
        [Description("Most tokens the Intent decodes per chunk (default 128).")]
        public int MaxNewTokens { get; init; } = 128;

        [CommandOption("--max-intent-tokens")]
        [Description("The Intent's context; the conversation ends when it is full (default 8192).")]
        public int MaxIntentTokens { get; init; } = 8192;

        [CommandOption("--max-chunks")]
        [Description("Stop after this many 0.708 s chunks (default 64).")]
        public int MaxChunks { get; init; } = 64;

        [CommandOption("--ffmpeg")]
        [Description("The ffmpeg executable the MP4 is muxed with (default: ffmpeg on PATH). Checked before anything loads.")]
        public string Ffmpeg { get; init; } = "ffmpeg";

        [CommandOption("-o|--output")]
        [Description("New or empty directory to write the conversation to (default: a new folder under the output root).")]
        public string? Output { get; init; }

        [CommandOption("-q|--quiet")]
        [Description("Suppress the per-chunk lines.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        DuoConversationScript script;
        try
        {
            script = DuoConversationScript.Read(settings.Script);
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException or ArgumentException)
        {
            return Fail(ex.Message);
        }
        if (Refusal(settings, script) is { } why)
        {
            return Fail(why);
        }
        try
        {
            return Run(settings, script);
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("\n[yellow]Cancelled.[/]");
            return 130;
        }
        catch (Exception ex)
        {
            return CliErrors.Report(ex, Modality.Video);
        }
    }

    /// <summary>Opens the conversation and records it. Returns 0 when the MP4 was written, 1 when only the frames and the soundtrack were (the mux
    /// failed), 130 when cancelled (what ran before is written).</summary>
    private static int Run(Settings settings, DuoConversationScript script)
    {
        string description = settings.Description ?? script.Description!;
        ImageData portrait = ImageDataCodec.DecodeUpright(File.ReadAllBytes(settings.Portrait ?? script.PortraitPath!));
        string? userImagePath = settings.UserImage ?? script.UserImagePath;
        ImageData? user = userImagePath is null ? null : ImageDataCodec.DecodeUpright(File.ReadAllBytes(userImagePath));
        DType? quant = settings.IntentQuant is { } q ? GgufQuantCache.ResolveQuant(q) : null;
        string output = settings.Output ?? Path.Combine(RepoPaths.OutputRoot(), $"duo-{DateTime.Now:yyyyMMdd-HHmmss}");

        using CancellationTokenSource cancel = new();
        using IDisposable cancelBinding = CommandRunner.BindCancelKey(cancel);
        // The same construction CommandRunner gives the other commands: --gpu composes onto the backend, no --gpu keeps the backend as typed.
        using InferenceEngine engine = settings.Gpu is { } gpu ? new(settings.Backend, gpu) : new(settings.Backend);
        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Video);
        Stopwatch watch = Stopwatch.StartNew();
        using DuoConversationSession session = engine.DuoConversations.OpenAsync(new DuoConversationRequest
        {
            Model = spec, Portrait = portrait, Description = description, Width = settings.Width, Height = settings.Height,
            Steps = settings.Steps, WindowFrames = settings.WindowFrames, Seed = settings.Seed, MaxNewTokens = settings.MaxNewTokens,
            MaxIntentTokens = settings.MaxIntentTokens,
            IntentQuant = quant, IntentQuantCache = settings.IntentQuantCache, IntentExtraDevices = Devices(settings.IntentDevices),
            IntentStageLayers = Split(settings.IntentSplit), UserImage = user, SpeechModel = settings.SpeechModel,
            SpeechEngine = settings.SpeechEngine, SpeechDevice = settings.SpeechDevice,
        }, cancel.Token).GetAwaiter().GetResult();
        double openSeconds = watch.Elapsed.TotalSeconds;
        AnsiConsole.MarkupLine(Markup.Escape(string.Create(CultureInfo.InvariantCulture,
            $"open {openSeconds:F1} s; {session.MemoryPlan.Describe()}; {script.Turns.Count} turns")));

        DuoConversationRecord record = DuoConversationRecorder.Run(session, script.Turns, output, settings.MaxChunks, chunk =>
        {
            if (settings.Quiet)
            {
                return;
            }
            AnsiConsole.MarkupLine(Markup.Escape(string.Create(CultureInfo.InvariantCulture,
                $"chunk {chunk.Index}: {(chunk.Speak ? "speak" : "wait ")} {chunk.Timings.EndToEndMilliseconds,8:F0} ms "
                + $"({chunk.Timings.RealTimeFactor:F1}x) intent {chunk.Timings.IntentMilliseconds:F0} "
                + $"denoise {chunk.Timings.DenoiseMilliseconds:F0} decode {chunk.Timings.DecodeMilliseconds:F0} | {chunk.Text}")));
        }, settings.Ffmpeg, cancel.Token);
        string summary = string.Create(CultureInfo.InvariantCulture,
            $"{record.Chunks} chunks, {record.Frames} frames {record.Width}x{record.Height}; real-time factor mean {record.MeanRealTimeFactor:F1}x, "
            + $"worst {record.WorstRealTimeFactor:F1}x; total {watch.Elapsed.TotalSeconds:F1} s");
        summary += (record.Capped ? $"; stopped at --max-chunks {settings.MaxChunks}" : "") + (record.EndReason is { } end ? $"; ended: {end}" : "");
        AnsiConsole.MarkupLine(Markup.Escape(summary));
        string written = record.Mp4Path is null ? " (no MP4: the mux failed)" : $", {record.Mp4Path}";
        AnsiConsole.MarkupLine(Markup.Escape($"wrote {record.Directory}{written}"));
        if (record.Cancelled)
        {
            AnsiConsole.MarkupLine("[yellow]Cancelled; the chunks before it are written.[/]");
            return 130;
        }
        return record.Mp4Path is null ? 1 : 0;
    }

    /// <summary>Why the command cannot run, checked before anything loads: the release folder, the assistant, a recogniser for spoken turns, the
    /// Intent options and ffmpeg.</summary>
    internal static string? Refusal(Settings settings, DuoConversationScript script)
    {
        if (string.IsNullOrWhiteSpace(settings.ModelPath) || !Directory.Exists(settings.ModelPath))
        {
            return "--model-path must name the release folder; nothing is downloaded.";
        }
        if (string.IsNullOrWhiteSpace(settings.Description ?? script.Description))
        {
            return "The assistant needs a description: --description or the script's description.";
        }
        string? portrait = settings.Portrait ?? script.PortraitPath;
        if (portrait is null || !File.Exists(portrait))
        {
            return "The assistant needs a portrait: --portrait or the script's portrait.";
        }
        if (settings.UserImage is { } image && !File.Exists(image))
        {
            return $"--user-image: {image} does not exist.";
        }
        if (script.HasSpeech && string.IsNullOrWhiteSpace(settings.SpeechModel))
        {
            return "The script has spoken turns; name a recogniser with --speech-model (a Whisper id or folder, or with --speech-engine qwen3-asr "
                + "the release's speech folder).";
        }
        if (settings.SpeechModel is null && !string.IsNullOrWhiteSpace(settings.SpeechEngine))
        {
            return "--speech-engine needs --speech-model, the files the recogniser opens from.";
        }
        if (settings.SpeechModel is null && settings.SpeechDevice is not null)
        {
            return "--speech-device needs --speech-model, the recogniser it places.";
        }
        // The engine resolves the same way when it opens, so a reference or a device refused here would be refused there with this message; the
        // device itself is checked against the machine when the engine opens it.
        if (settings.SpeechModel is { } speech && DuoSpeechSelection.Refusal(settings.SpeechEngine, speech, settings.SpeechDevice) is { } heard)
        {
            return heard;
        }
        if (settings.Output is { } output && Directory.Exists(output) && Directory.EnumerateFileSystemEntries(output).Any())
        {
            return $"-o: '{output}' is not empty; leftover frames would join the video. Give a new or empty folder.";
        }
        if (settings.IntentQuant is { } q && GgufQuantCache.ResolveQuant(q) is null)
        {
            return $"--intent-quant: unknown block type '{q}'.";
        }
        if (settings.IntentQuant is not null && string.IsNullOrWhiteSpace(settings.IntentQuantCache))
        {
            return "--intent-quant needs --intent-quant-cache, the file its converted weights are cached in.";
        }
        if (DeviceRefusal(settings) is { } device)
        {
            return device;
        }
        if (settings.IntentSplit is { } split && Split(split) is null)
        {
            return $"--intent-split: '{split}' is not a comma-separated list of layer counts.";
        }
        if (settings.MaxChunks < 1)
        {
            return "--max-chunks must be at least 1.";
        }
        return FfmpegRuns(settings.Ffmpeg)
            ? null
            : $"ffmpeg ('{settings.Ffmpeg}') does not run; the conversation is muxed with it. Install it or pass --ffmpeg.";
    }

    /// <summary>Why the backend, <c>--gpu</c> or <c>--intent-devices</c> cannot be used, or null. Syntax only, so it is checked before anything loads
    /// without touching the driver; the engine still range-checks an ordinal against the machine when it builds the backend. A bad selector gets
    /// the message <see cref="BackendFactory.Validate"/> gives every other command.</summary>
    internal static string? DeviceRefusal(Settings settings)
    {
        if (settings.Gpu < 0)
        {
            return "--gpu must be a non-negative CUDA ordinal.";
        }
        if (settings.Gpu is not null && BackendFactory.HasExplicitOrdinal(settings.Backend))
        {
            return $"-b '{settings.Backend}' already names a device; name it once, as -b cuda:1 or --gpu 1.";
        }
        string selector;
        try
        {
            selector = settings.Gpu is { } gpu ? BackendFactory.WithOrdinal(settings.Backend, gpu) : settings.Backend;
        }
        catch (ArgumentException ex)
        {
            return $"-b/--gpu: {ex.Message}";
        }
        if (SelectorRefusal(selector) is { } bad)
        {
            return $"-b/--gpu: {bad}";
        }
        string[] extra = [.. Devices(settings.IntentDevices)];
        foreach (string device in extra)
        {
            if (SelectorRefusal(device) is { } why)
            {
                return $"--intent-devices: {why}";
            }
        }
        // 'auto' resolves against the driver, so only explicit devices are compared; the engine's own device is already the Intent's first stage,
        // and a repeat would place two stages on one card.
        string[] keys = [.. new[] { selector }.Concat(extra).Where(d => BackendFactory.Kind(d) != "auto").Select(BackendFactory.CanonicalDeviceKey)];
        if (BackendFactory.Kind(selector) != "auto" && keys.Skip(1).Contains(keys[0], StringComparer.Ordinal))
        {
            return $"--intent-devices: {keys[0]} is the engine's own device (-b/--gpu), which already runs the Intent's first stage; list only the extra devices.";
        }
        return keys.Distinct(StringComparer.Ordinal).Count() == keys.Length
            ? null
            : $"--intent-devices: '{settings.IntentDevices}' names a device twice.";
    }

    private static string? SelectorRefusal(string selector)
    {
        if (BackendFactory.IsValidSelector(selector))
        {
            return null;
        }
        try
        {
            BackendFactory.Validate(selector);   // an invalid selector throws its message before any driver query
        }
        catch (ArgumentException ex)
        {
            return ex.Message;
        }
        return $"Unknown backend '{selector}'.";
    }

    /// <summary>The Intent's extra devices from <c>--intent-devices</c>: split on ',' or '+' (the form the layer-split key uses, <c>cuda:0+cuda:1</c>).</summary>
    internal static IReadOnlyList<string> Devices(string? list) =>
        list is null ? [] : [.. list.Split([',', '+'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)];

    private static IReadOnlyList<int>? Split(string? list)
    {
        if (list is null)
        {
            return null;
        }
        List<int> counts = [];
        foreach (string part in list.Split(',', StringSplitOptions.TrimEntries))
        {
            if (!int.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture, out int n) || n < 1)
            {
                return null;
            }
            counts.Add(n);
        }
        return counts;
    }

    private static bool FfmpegRuns(string ffmpeg)
    {
        try
        {
            using Process? process = Process.Start(new ProcessStartInfo(ffmpeg, "-version")
            {
                RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
            });
            if (process is null)
            {
                return false;
            }
            process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            return process.ExitCode == 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }

    private static int Fail(string message)
    {
        AnsiConsole.MarkupLine($"[red]{Markup.Escape(message)}[/]");
        return 1;
    }
}
