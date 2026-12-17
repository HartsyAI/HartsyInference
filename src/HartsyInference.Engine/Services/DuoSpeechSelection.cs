using System.Globalization;
using System.Text.Json;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;

namespace HartsyInference.Engine.Services;

/// <summary>Which recogniser hears a Duo conversation's spoken turns, and the folder it opens from. The CLI, the HTTP open, the live open and the
/// conversation service all resolve through <see cref="Resolve"/>, so they accept and refuse the same references with the same messages. Nothing is
/// ever downloaded.</summary>
/// <remarks>
/// <list type="bullet">
/// <item><c>whisper</c> (the default) takes a Whisper id (<c>whisper:base</c>, <c>distilwhisper:large-v3</c>), resolved only to its folder under
/// the models root (<c>audio/stt/openai--whisper-base</c>), or a local folder holding a Whisper checkpoint. Both open from that folder.</item>
/// <item><c>qwen3-asr</c>, Duo's own recogniser, takes a Duo release's speech folder: the one holding <c>recognizer/</c> and
/// <c>forced-aligner/</c>.</item>
/// </list>
/// Refusals name no absolute path, so they can reach an HTTP client: a folder is not echoed, and an id's expected folder is named relative to the
/// models root.
/// <para>A speech device places Qwen3-ASR (<see cref="RecognizerDevice"/>, <see cref="AlignerDevice"/>); Whisper always runs on the engine's
/// device.</para>
/// </remarks>
public sealed record DuoSpeechSelection
{
    /// <summary>The Whisper stand-in's engine name, the default.</summary>
    public const string Whisper = "whisper";

    /// <summary>Duo's own recogniser, Qwen3-ASR with Qwen3-ForcedAligner.</summary>
    public const string Qwen3Asr = "qwen3-asr";

    private static readonly string[] Engines = [Whisper, Qwen3Asr];

    /// <summary>The Whisper sizes an id may name (the releases <c>whisper:&lt;size&gt;</c> resolves to).</summary>
    private static readonly string[] WhisperSizes =
        ["tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large", "large-v2", "large-v3", "large-v3-turbo", "turbo"];

    /// <summary>The distil-whisper sizes an id may name.</summary>
    private static readonly string[] DistilSizes = ["large-v2", "large-v3", "large-v3.5", "medium.en", "small.en"];

    private static readonly string[] WhisperFileNames = [.. WhisperPipeline.ModelFiles.Where(f => f.Required).Select(f => f.Name)];

    /// <summary>What <c>Qwen3AsrRecognizer.Open</c> reads from the recogniser's folder besides its shards: the tokenizer comes from it.</summary>
    private static readonly string[] RecognizerFiles = ["config.json", "tokenizer_config.json", "vocab.json", "merges.txt"];

    /// <summary>What it reads from the aligner's folder besides its shards: the aligner adds its timestamp token through its tokenizer config.</summary>
    private static readonly string[] AlignerFiles = ["config.json", "tokenizer_config.json"];

    /// <summary>The engine: <see cref="Whisper"/> or <see cref="Qwen3Asr"/>.</summary>
    public required string Engine { get; init; }

    /// <summary>The reference as given: an id or a folder.</summary>
    public required string Reference { get; init; }

    /// <summary>The folder the recogniser opens from: the Whisper checkpoint, or the speech folder.</summary>
    public required string Folder { get; init; }

    /// <summary>The Hugging Face repo a Whisper id names (its folder's name and its cache key), or null for a folder.</summary>
    public string? WhisperRepo { get; init; }

    /// <summary>The device Qwen3-ASR's recogniser runs on, as given (see <see cref="DeviceSelector"/>); null runs it on the engine's.</summary>
    public string? RecognizerDevice { get; init; }

    /// <summary>The device the forced aligner runs on, as given; null runs it beside the recogniser.</summary>
    public string? AlignerDevice { get; init; }

    /// <summary>The engine <paramref name="engine"/> names, <see cref="Whisper"/> when it is null or blank.</summary>
    /// <exception cref="ArgumentException">It names neither engine.</exception>
    public static string EngineName(string? engine)
    {
        if (string.IsNullOrWhiteSpace(engine))
        {
            return Whisper;
        }
        string name = engine.Trim().ToLowerInvariant();
        return Engines.Contains(name, StringComparer.Ordinal) ? name
            : throw new ArgumentException($"Unknown speech engine '{engine}'; use {Whisper} or {Qwen3Asr}.", nameof(engine));
    }

    /// <summary>Whether <paramref name="reference"/> is a Whisper id (a word-timing family before an optional <c>:variant</c>) rather than a
    /// folder.</summary>
    public static bool IsWhisperId(string reference) =>
        !string.IsNullOrWhiteSpace(reference) && !Path.IsPathRooted(reference) && SttCatalog.IsWhisperFamily(ModelSelector.Parse(reference).Id);

    /// <summary>Resolves <paramref name="reference"/> for <paramref name="engine"/> (null takes <see cref="Whisper"/>) and checks its files are
    /// on disk. <paramref name="device"/> places Qwen3-ASR: one device for both models, or the recogniser's and the aligner's separated by a
    /// comma (<c>0,cpu</c>). Each is an ordinal of the engine's GPU kind (<c>1</c>), <c>cuda:N</c>, <c>vulkan:N</c> or <c>cpu</c>; the syntax
    /// is checked here, the device itself when the conversation opens.</summary>
    /// <exception cref="ArgumentException">The engine is unknown, the reference is neither an id nor a folder of the kind it takes, or the device
    /// is not one (or is given for Whisper).</exception>
    /// <exception cref="FileNotFoundException">The id's folder, or a folder's required files, are not on disk.</exception>
    public static DuoSpeechSelection Resolve(string? engine, string reference, string? device = null)
    {
        string name = EngineName(engine);
        if (string.IsNullOrWhiteSpace(reference))
        {
            throw new ArgumentException("A speech model must be named: a Whisper id or folder, or the Qwen3-ASR speech folder.", nameof(reference));
        }
        (string Recognizer, string? Aligner)? devices = Devices(name, device);
        DuoSpeechSelection selection = name == Qwen3Asr ? ResolveQwen3Asr(reference) : ResolveWhisper(reference);
        return devices is { } placed ? selection with { RecognizerDevice = placed.Recognizer, AlignerDevice = placed.Aligner } : selection;
    }

    /// <summary>Why <see cref="Resolve"/> refuses, or null when it resolves.</summary>
    public static string? Refusal(string? engine, string reference, string? device = null)
    {
        try
        {
            Resolve(engine, reference, device);
            return null;
        }
        catch (Exception ex) when (ex is ArgumentException or FileNotFoundException)
        {
            return ex.Message;
        }
    }

    /// <summary>The refusal for a reference that is neither an id (for Whisper) nor an existing folder: the message <see cref="Resolve"/> gives,
    /// for a caller (the HTTP open) that has already looked for the folder somewhere else.</summary>
    public static string NotFoundRefusal(string? engine, string reference) => EngineName(engine) == Qwen3Asr
        ? $"The {Qwen3Asr} speech model must be an existing folder: a Duo release's speech folder, holding recognizer/ and forced-aligner/. "
            + "Nothing is downloaded."
        : $"Speech model '{reference}' is neither a Whisper id (whisper:<size> or distilwhisper:<size>) nor an existing folder. Nothing is "
            + "downloaded.";

    /// <summary>The backend selector <paramref name="device"/> (one entry of a speech device) names for an engine on <paramref name="engineDevice"/>:
    /// an ordinal takes the engine's GPU kind, a selector is kept.</summary>
    /// <exception cref="ArgumentException">An ordinal on an engine that runs on the CPU.</exception>
    public static string DeviceSelector(string device, DeviceKind engineDevice)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(device);
        string entry = device.Trim().ToLowerInvariant();
        if (!IsOrdinal(entry))
        {
            return entry;
        }
        return engineDevice.Type switch
        {
            DeviceType.Cuda => $"cuda:{int.Parse(entry, CultureInfo.InvariantCulture)}",
            DeviceType.Vulkan => $"vulkan:{int.Parse(entry, CultureInfo.InvariantCulture)}",
            _ => throw new ArgumentException($"Speech device '{device}' is an ordinal, but the engine runs on {engineDevice}; name the device "
                + "(cuda:N or vulkan:N) or cpu.", nameof(device)),
        };
    }

    /// <summary>Opens the recogniser on the engine's device (see <see cref="OpenAsync(InferenceEngine, DuoSpeechPlacement, CancellationToken)"/>).</summary>
    internal Task<IDuoUserSpeechTranscriber> OpenAsync(InferenceEngine engine, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return OpenAsync(engine, DuoSpeechPlacement.On(engine.ComputeBackend), cancel);
    }

    /// <summary>Opens the recogniser on <paramref name="placement"/>'s devices. The caller disposes it inside those devices' slots, as a conversation
    /// releases its parts. Whisper opens on the engine's device.</summary>
    /// <exception cref="DuoSpeechModelException">The files are there but do not open; the message names no path, the log has the cause.</exception>
    internal async Task<IDuoUserSpeechTranscriber> OpenAsync(InferenceEngine engine, DuoSpeechPlacement placement, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(placement);
        string folder = Path.GetFullPath(Folder);
        // A folder is labelled by its own name only, so a result or a refusal never carries a server path.
        string label = WhisperRepo ?? Path.GetFileName(Path.TrimEndingDirectorySeparator(folder));
        try
        {
            if (Engine == Qwen3Asr)
            {
                (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(folder);
                // The session's cancellation is not the open's: a decode stops when its own call is cancelled.
                return await Task.Run(() => Qwen3AsrDuoUserSpeechTranscriber.Open(placement.Recognizer, placement.Aligner, recognizer, aligner,
                    Qwen3AsrDuoUserSpeechTranscriber.TowerMatrixDType, disposedInsideDeviceSlot: true), cancel).ConfigureAwait(false);
            }
            ITranscriberLease lease = await engine.TranscribeInternal.OpenWhisperFolderAsync(folder, WhisperRepo ?? folder, WhisperRepo, cancel)
                .ConfigureAwait(false);
            try
            {
                return new WhisperDuoUserSpeechTranscriber(lease, label, acquireDevice: () => DeviceGate.Acquire(engine.ComputeBackend));
            }
            catch
            {
                lease.Dispose();
                throw;
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            Logs.Error($"[DuoSpeech] The {Engine} speech model at '{folder}' did not open: {ex}");
            throw new DuoSpeechModelException($"The {Engine} speech model '{label}' did not open ({ex.GetType().Name}); its files are there but "
                + "could not be read as that model. The server log has the cause.", ex);
        }
    }

    /// <summary>The recogniser's and the aligner's devices <paramref name="device"/> gives, or null when it is null.</summary>
    private static (string Recognizer, string? Aligner)? Devices(string engine, string? device)
    {
        if (device is null)
        {
            return null;
        }
        string[] entries = device.Split(',', StringSplitOptions.TrimEntries);
        if (entries.Length > 2 || !entries.All(IsDevice))
        {
            throw new ArgumentException($"Speech device '{device}' is not a device: give an ordinal of the engine's GPU kind (1), cuda:N, vulkan:N or "
                + $"cpu, and for {Qwen3Asr} optionally the forced aligner's after a comma (0,cpu).", nameof(device));
        }
        if (engine != Qwen3Asr)
        {
            throw new ArgumentException($"A speech device places {Qwen3Asr} only; {engine} runs on the engine's device. Leave the speech device out.",
                nameof(device));
        }
        return (entries[0].ToLowerInvariant(), entries.Length == 2 ? entries[1].ToLowerInvariant() : null);
    }

    /// <summary>An ordinal (up to two digits) or a <c>cuda</c>, <c>vulkan</c> or <c>cpu</c> selector; <c>auto</c> names no device.</summary>
    private static bool IsDevice(string entry) => IsOrdinal(entry)
        || (BackendFactory.IsValidSelector(entry) && BackendFactory.Kind(entry) is "cuda" or "vulkan" or "cpu");

    private static bool IsOrdinal(string entry) => entry.Length is > 0 and <= 2 && entry.All(char.IsAsciiDigit);

    private static DuoSpeechSelection ResolveWhisper(string reference)
    {
        if (IsWhisperId(reference))
        {
            string repo = WhisperRepoOf(reference);
            string stt = Path.GetFullPath(Path.Combine(AudioModelRoot.Location(), "stt"));
            string folder = Path.GetFullPath(Path.Combine(stt, repo.Replace("/", "--", StringComparison.Ordinal)));
            // A variant may carry a repo id; one that is not a single folder name (a '\' or '..') would leave the models root.
            if (!string.Equals(Path.GetDirectoryName(folder), stt, StringComparison.Ordinal) || repo.Contains("..", StringComparison.Ordinal))
            {
                throw new ArgumentException($"Speech model '{reference}' does not name a Whisper repo folder (owner/name).", nameof(reference));
            }
            string shown = Path.GetRelativePath(RepoPaths.ModelsRoot(), folder).Replace('\\', '/');
            if (Missing(folder, WhisperFileNames) is { } missing)
            {
                throw new FileNotFoundException($"Whisper model '{reference}' is not on disk: {missing} expected in {shown} under the models "
                    + "root. Nothing is downloaded; place the files there, or give the model's folder.");
            }
            RequireModelType(folder, "whisper", $"{shown}/config.json under the models root");
            return new DuoSpeechSelection { Engine = Whisper, Reference = reference, Folder = folder, WhisperRepo = repo };
        }
        if (!Directory.Exists(reference))
        {
            throw new ArgumentException(NotFoundRefusal(Whisper, reference), nameof(reference));
        }
        if (Qwen3AsrHint(reference) is { } hint)
        {
            throw new ArgumentException($"The folder holds Qwen3-ASR, not Whisper: {hint}", nameof(reference));
        }
        if (Missing(reference, WhisperFileNames) is { } absent)
        {
            throw new FileNotFoundException($"The Whisper model folder has no {absent}.");
        }
        RequireModelType(reference, "whisper", "the folder's config.json");
        return new DuoSpeechSelection { Engine = Whisper, Reference = reference, Folder = reference };
    }

    /// <summary>The repo a Whisper id names. A bare family or a known size resolves; an unknown size is refused rather than read as the
    /// family's default, and a full repo id (<c>whisper:owner/name</c>) passes through.</summary>
    private static string WhisperRepoOf(string reference)
    {
        ModelSelector selector = ModelSelector.Parse(reference);
        string? variant = selector.Variant;
        string[] sizes = selector.Id == "distilwhisper" ? DistilSizes : WhisperSizes;
        if (variant is not null && !variant.Contains('/', StringComparison.Ordinal) && !sizes.Contains(variant.ToLowerInvariant(), StringComparer.Ordinal))
        {
            throw new ArgumentException($"Speech model '{reference}' names no {selector.Id} size; use one of {string.Join(", ", sizes)}, or "
                + "give the model's folder.", nameof(reference));
        }
        return SttCatalog.Resolve(selector.Id).ResolveRepo(variant ?? reference.Trim());
    }

    private static DuoSpeechSelection ResolveQwen3Asr(string reference)
    {
        if (!Directory.Exists(reference))
        {
            throw new ArgumentException(NotFoundRefusal(Qwen3Asr, reference), nameof(reference));
        }
        (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(reference);
        if (!Directory.Exists(recognizer) && !Directory.Exists(aligner) && ModelTypes(Path.Combine(reference, "config.json")) is { Root: "qwen3_asr" } own)
        {
            string which = own.Thinker == "qwen3_forced_aligner" ? "forced-aligner/" : "recognizer/";
            throw new ArgumentException($"The folder is the release's {which} itself; give its parent, the speech folder holding recognizer/ and "
                + "forced-aligner/.", nameof(reference));
        }
        foreach ((string folder, string shown, string[] files) in new[] { (recognizer, "recognizer", RecognizerFiles), (aligner, "forced-aligner", AlignerFiles) })
        {
            string? missing = Missing(folder, files);
            if (missing is null && Directory.Exists(folder) && Directory.GetFiles(folder, "*.safetensors").Length == 0)
            {
                missing = "*.safetensors";
            }
            if (missing is not null)
            {
                string named = string.Join(", ", missing.Split(", ").Select(name => $"{shown}/{name}"));
                throw new FileNotFoundException($"The speech folder has no {named}; {Qwen3Asr} takes a Duo release's speech folder, holding "
                    + "recognizer/ and forced-aligner/. Nothing is downloaded.");
            }
        }
        RequireModelType(recognizer, "qwen3_asr", "recognizer/config.json", thinker: "qwen3_asr");
        RequireModelType(aligner, "qwen3_asr", "forced-aligner/config.json", thinker: "qwen3_forced_aligner");
        return new DuoSpeechSelection { Engine = Qwen3Asr, Reference = reference, Folder = reference };
    }

    /// <summary>Why <paramref name="folder"/> looks like Qwen3-ASR (a speech folder, or one of its two checkpoints), or null.</summary>
    private static string? Qwen3AsrHint(string folder)
    {
        if (Directory.Exists(Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(folder).Recognizer))
        {
            return $"it holds recognizer/. For Duo's own recogniser, set the speech engine to {Qwen3Asr}.";
        }
        return ModelTypes(Path.Combine(folder, "config.json")) is { Root: "qwen3_asr" } types
            ? $"it is the release's {(types.Thinker == "qwen3_forced_aligner" ? "forced-aligner/" : "recognizer/")}. Set the speech engine to "
                + $"{Qwen3Asr} and give its parent, the speech folder."
            : null;
    }

    /// <summary>Refuses a folder whose <c>config.json</c> is another model's, naming the engine that takes it.</summary>
    private static void RequireModelType(string folder, string expected, string shown, string? thinker = null)
    {
        (string? root, string? inner) = ModelTypes(Path.Combine(folder, "config.json"))
            ?? throw new ArgumentException($"{shown} is not a readable model config.");
        if (root == expected && (thinker is null || inner == thinker))
        {
            return;
        }
        string found = root == "qwen3_asr" && inner is not null ? $"{root} ({inner})" : root ?? "no model_type";
        string engine = root == expected ? "" : root switch
        {
            "whisper" => $" That is a {Whisper} model.",
            "qwen3_asr" => $" That is Qwen3-ASR: set the speech engine to {Qwen3Asr} and give the speech folder.",
            _ => "",
        };
        throw new ArgumentException($"{shown} is {found}, not {expected}{(thinker is null ? "" : $" ({thinker})")}.{engine}");
    }

    /// <summary>A config's <c>model_type</c> and its <c>thinker_config.model_type</c>, or null when it is missing or not JSON.</summary>
    private static (string? Root, string? Thinker)? ModelTypes(string configPath)
    {
        if (!File.Exists(configPath))
        {
            return null;
        }
        try
        {
            using FileStream stream = File.OpenRead(configPath);
            using JsonDocument document = JsonDocument.Parse(stream);
            JsonElement root = document.RootElement;
            string? Type(JsonElement e) => e.ValueKind == JsonValueKind.Object && e.TryGetProperty("model_type", out JsonElement t)
                && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
            return (Type(root), root.ValueKind == JsonValueKind.Object && root.TryGetProperty("thinker_config", out JsonElement inner) ? Type(inner) : null);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The files of <paramref name="names"/> missing from <paramref name="folder"/>, joined, or null when it holds them all.</summary>
    private static string? Missing(string folder, string[] names)
    {
        string[] missing = [.. names.Where(name => !File.Exists(Path.Combine(folder, name)))];
        return missing.Length == 0 ? null : string.Join(", ", missing);
    }
}
