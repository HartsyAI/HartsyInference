using System.Text.RegularExpressions;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.API.Endpoints;

/// <summary>Over HTTP every path a Duo conversation request names lies under the models root, the rule <see cref="DuoRunFolderGate"/> applies to a
/// run folder: the release folder, the Intent's quant cache and the recogniser. The quant cache defaults to a server-chosen file under the models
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
        if (Resolve(request.SpeechModel, modelsRoot, "speechModel", requiredKind: Kind.Existing, out string? speech) is { } speechRefused)
        {
            return speechRefused;
        }
        request.SpeechModel = speech;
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
