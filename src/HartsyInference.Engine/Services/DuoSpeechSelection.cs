using HartsyInference.Audio.Pipelines;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;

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
/// </remarks>
public sealed record DuoSpeechSelection
{
    /// <summary>The Whisper stand-in's engine name, the default.</summary>
    public const string Whisper = "whisper";

    /// <summary>Duo's own recogniser, Qwen3-ASR with Qwen3-ForcedAligner.</summary>
    public const string Qwen3Asr = "qwen3-asr";

    private static readonly string[] Engines = [Whisper, Qwen3Asr];

    /// <summary>The engine: <see cref="Whisper"/> or <see cref="Qwen3Asr"/>.</summary>
    public required string Engine { get; init; }

    /// <summary>The reference as given: an id or a folder.</summary>
    public required string Reference { get; init; }

    /// <summary>The folder the recogniser opens from: the Whisper checkpoint, or the speech folder.</summary>
    public required string Folder { get; init; }

    /// <summary>The Hugging Face repo a Whisper id names (its folder's name and its cache key), or null for a folder.</summary>
    public string? WhisperRepo { get; init; }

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
        !string.IsNullOrWhiteSpace(reference) && !Path.IsPathRooted(reference) && SttCatalog.TimesWords(ModelSelector.Parse(reference).Id);

    /// <summary>Resolves <paramref name="reference"/> for <paramref name="engine"/> (null takes <see cref="Whisper"/>) and checks its files are
    /// on disk.</summary>
    /// <exception cref="ArgumentException">The engine is unknown, or the reference is neither an id nor a folder of the kind it takes.</exception>
    /// <exception cref="FileNotFoundException">The id's folder, or a folder's required files, are not on disk.</exception>
    public static DuoSpeechSelection Resolve(string? engine, string reference)
    {
        string name = EngineName(engine);
        if (string.IsNullOrWhiteSpace(reference))
        {
            throw new ArgumentException("A speech model must be named: a Whisper id or folder, or the Qwen3-ASR speech folder.", nameof(reference));
        }
        return name == Qwen3Asr ? ResolveQwen3Asr(reference) : ResolveWhisper(reference);
    }

    /// <summary>Why <see cref="Resolve"/> refuses, or null when it resolves.</summary>
    public static string? Refusal(string? engine, string reference)
    {
        try
        {
            Resolve(engine, reference);
            return null;
        }
        catch (Exception ex) when (ex is ArgumentException or FileNotFoundException)
        {
            return ex.Message;
        }
    }

    /// <summary>Opens the recogniser on <paramref name="engine"/>'s device. The caller disposes it inside the engine's device slot, as a
    /// conversation releases its parts.</summary>
    internal async Task<IDuoUserSpeechTranscriber> OpenAsync(InferenceEngine engine, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (Engine == Qwen3Asr)
        {
            (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(Folder);
            // The session's cancellation is not the open's: a decode stops when its own call is cancelled.
            return await Task.Run(() => Qwen3AsrDuoUserSpeechTranscriber.Open(engine, recognizer, aligner, disposedInsideDeviceSlot: true), cancel)
                .ConfigureAwait(false);
        }
        string folder = Path.GetFullPath(Folder);
        // A folder is labelled by its own name only, so a result never carries a server path.
        string label = WhisperRepo ?? Path.GetFileName(Path.TrimEndingDirectorySeparator(folder));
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

    private static DuoSpeechSelection ResolveWhisper(string reference)
    {
        if (IsWhisperId(reference))
        {
            ModelSelector selector = ModelSelector.Parse(reference);
            string repo = SttCatalog.Resolve(selector.Id).ResolveRepo(selector.Variant ?? reference.Trim());
            string stt = Path.GetFullPath(Path.Combine(AudioModelRoot.Location(), "stt"));
            string folder = Path.GetFullPath(Path.Combine(stt, repo.Replace("/", "--", StringComparison.Ordinal)));
            // A variant may carry a repo id; one that is not a single folder name (a '\' or '..') would leave the models root.
            if (!string.Equals(Path.GetDirectoryName(folder), stt, StringComparison.Ordinal) || repo.Contains("..", StringComparison.Ordinal))
            {
                throw new ArgumentException($"Speech model '{reference}' does not name a Whisper repo folder (owner/name).", nameof(reference));
            }
            if (MissingWhisperFiles(folder) is { } missing)
            {
                string shown = Path.GetRelativePath(RepoPaths.ModelsRoot(), folder).Replace('\\', '/');
                throw new FileNotFoundException($"Whisper model '{reference}' is not on disk: {missing} expected in {shown} under the models "
                    + "root. Nothing is downloaded; place the files there, or give the model's folder.");
            }
            return new DuoSpeechSelection { Engine = Whisper, Reference = reference, Folder = folder, WhisperRepo = repo };
        }
        if (!Directory.Exists(reference))
        {
            throw new ArgumentException($"Speech model '{reference}' is neither a Whisper id (whisper:<size> or distilwhisper:<size>) nor an existing "
                + "folder. Nothing is downloaded.", nameof(reference));
        }
        if (MissingWhisperFiles(reference) is { } absent)
        {
            string hint = Directory.Exists(Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(reference).Recognizer)
                ? $" It holds recognizer/: for Duo's own recogniser, set the speech engine to {Qwen3Asr}." : "";
            throw new FileNotFoundException($"The Whisper model folder has no {absent}.{hint}");
        }
        return new DuoSpeechSelection { Engine = Whisper, Reference = reference, Folder = reference };
    }

    private static DuoSpeechSelection ResolveQwen3Asr(string reference)
    {
        if (!Directory.Exists(reference))
        {
            throw new ArgumentException($"The {Qwen3Asr} speech model must be an existing folder: a Duo release's speech folder, holding recognizer/ and "
                + "forced-aligner/. Nothing is downloaded.", nameof(reference));
        }
        (string recognizer, string aligner) = Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(reference);
        foreach ((string folder, string shown) in new[] { (recognizer, "recognizer"), (aligner, "forced-aligner") })
        {
            if (!File.Exists(Path.Combine(folder, "config.json")))
            {
                throw new FileNotFoundException($"The speech folder has no {shown}/config.json; {Qwen3Asr} takes a Duo release's speech folder, "
                    + "holding recognizer/ and forced-aligner/.");
            }
        }
        return new DuoSpeechSelection { Engine = Qwen3Asr, Reference = reference, Folder = reference };
    }

    /// <summary>The required Whisper files missing from <paramref name="folder"/>, joined, or null when it holds them all.</summary>
    private static string? MissingWhisperFiles(string folder)
    {
        string[] missing = [.. WhisperPipeline.ModelFiles.Where(f => f.Required && !File.Exists(Path.Combine(folder, f.Name))).Select(f => f.Name)];
        return missing.Length == 0 ? null : string.Join(", ", missing);
    }
}
