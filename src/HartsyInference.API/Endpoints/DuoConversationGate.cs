using System.Text.RegularExpressions;
using HartsyInference.Engine;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.API.Endpoints;

/// <summary>Over HTTP every path a Duo conversation request names lies under the models root, the rule <see cref="DuoRunFolderGate"/> applies to a
/// run folder: the release folder, the Intent's quant cache and the recogniser's folder (a Whisper id resolves only under it too). The quant cache defaults to a server-chosen file under the models
/// root's <c>_cache</c> folder. A refusal repeats the value as the client sent it, never a resolved server path.</summary>
internal static partial class DuoConversationGate
{
    /// <summary>The folder under the models root a quantized Intent's converted weights are cached in by default.</summary>
    public const string CacheFolder = "_cache/duo-intent";

    /// <summary>Resolves the request's paths under the models root in place; returns the 400 or 404 to answer with, else null.</summary>
    public static IResult? Confine(NativeDuoOpenRequest request)
    {
        string modelsRoot = Path.GetFullPath(RepoPaths.ModelsRoot());
        if (Resolve(request.ModelPath, modelsRoot, "modelPath", requiredKind: Kind.Folder, out string? release) is { } refused)
        {
            return refused;
        }
        request.ModelPath = release;
        if (ConfineSpeech(request, modelsRoot) is { } speechRefused)
        {
            return speechRefused;
        }
        if (Resolve(request.IntentQuantCache, modelsRoot, "intentQuantCache", requiredKind: Kind.Any, out string? cache) is { } cacheRefused)
        {
            return cacheRefused;
        }
        if (request.IntentQuant is { } quantName && GgufQuantCache.ResolveQuant(quantName) is null)
        {
            return Refuse("intentQuant", $"'{quantName}' is not a block type (q8_0, q6_k, q5_k, q4_k).");
        }
        if (cache is null && request.IntentQuant is { } quant)
        {
            string name = Path.GetFileName(release!.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            cache = Path.Combine(modelsRoot, CacheFolder, $"{name}-{quant.Trim().ToLowerInvariant()}.gguf");
            Directory.CreateDirectory(Path.GetDirectoryName(cache)!);
        }
        request.IntentQuantCache = cache;
        foreach (string device in request.IntentDevices ?? [])
        {
            if (!DeviceSelector().IsMatch(device))
            {
                return Refuse("intentDevices", $"'{device}' is not a device (cuda:N or vulkan:N).");
            }
        }
        return null;
    }

    /// <summary>The recogniser: the engine's name checked, a folder confined under the models root and resolved in place, then both checked with the
    /// speech device by the engine's own resolver (<see cref="DuoSpeechSelection"/>), which a Whisper id resolves only under the models root. The
    /// resolver's messages name no absolute path.</summary>
    private static IResult? ConfineSpeech(NativeDuoOpenRequest request, string modelsRoot)
    {
        string engine;
        try
        {
            engine = DuoSpeechSelection.EngineName(request.SpeechEngine);
        }
        catch (ArgumentException ex)
        {
            return Refuse("speechEngine:", ex.Message);
        }
        if (request.SpeechModel is not { } speech)
        {
            if (!string.IsNullOrWhiteSpace(request.SpeechEngine))
            {
                return Refuse("speechEngine", "needs speechModel, the files the recogniser opens from.");
            }
            return request.SpeechDevice is null ? null : Refuse("speechDevice", "needs speechModel, the recogniser it places.");
        }
        if (engine == DuoSpeechSelection.Qwen3Asr || !DuoSpeechSelection.IsWhisperId(speech))
        {
            if (Resolve(speech, modelsRoot, "speechModel", requiredKind: Kind.Any, out string? folder) is { } refused)
            {
                return refused;
            }
            // Not found under the models root: the message the CLI and the engine give for a reference that is no folder.
            if (!Directory.Exists(folder))
            {
                return Refuse("speechModel:", DuoSpeechSelection.NotFoundRefusal(engine, speech));
            }
            request.SpeechModel = folder;
        }
        // The device's syntax is the resolver's to refuse, with the message the CLI gives; whether the machine has it is checked at open.
        try
        {
            DuoSpeechSelection.Resolve(engine, request.SpeechModel!, request.SpeechDevice);
            return null;
        }
        catch (FileNotFoundException ex)
        {
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, $"speechModel: {ex.Message}", "invalid_request_error");
        }
        catch (ArgumentException ex)
        {
            return Refuse(ex.ParamName == "device" ? "speechDevice:" : "speechModel:", ex.Message);
        }
    }

    private enum Kind
    {
        Any,
        Folder,
        Existing,
    }

    private static IResult? Resolve(string? value, string modelsRoot, string field, Kind requiredKind, out string? full)
    {
        full = null;
        if (value is null)
        {
            return requiredKind == Kind.Folder ? Refuse(field, "is required: the release folder under the models root.") : null;
        }
        if (string.IsNullOrWhiteSpace(value))
        {
            return Refuse(field, "must be a path.");
        }
        try
        {
            full = Path.GetFullPath(value, modelsRoot);
        }
        catch (ArgumentException)
        {
            return Refuse(field, "is not a valid path.");
        }
        if (!PackageListing.IsUnder(full, modelsRoot))
        {
            return Refuse(field, $"'{value}' is outside the models root; over HTTP a Duo path must be under it.");
        }
        bool exists = requiredKind == Kind.Folder ? Directory.Exists(full) : File.Exists(full) || Directory.Exists(full);
        if (requiredKind != Kind.Any && !exists)
        {
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound,
                $"{field}: '{value}' does not exist under the models root.", "invalid_request_error");
        }
        return null;
    }

    private static IResult Refuse(string field, string reason) =>
        HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, $"{field} {reason}", "invalid_request_error");

    [GeneratedRegex(@"^(cuda|vulkan):\d{1,2}$")]
    private static partial Regex DeviceSelector();
}
