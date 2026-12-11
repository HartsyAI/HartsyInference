using System.Text.Json;
using HartsyInference.Engine;

namespace HartsyInference.API.Endpoints;

/// <summary>Over HTTP a folder named in a request's <c>Extra</c> must lie under the models root, the rule <see cref="PackageListing"/> applies
/// to the directories a client may name. The engine and the command line take any folder.</summary>
internal static class RequestFolderGate
{
    /// <summary>Resolves the folder <paramref name="value"/> under the models root (a relative one is taken under it) into
    /// <paramref name="full"/>. Returns the 400 to answer with when the value is not a folder name under that root, the 404 when no such folder
    /// exists, else null. A message repeats the value as given, never the resolved server path.</summary>
    /// <param name="key">The <c>Extra</c> key, for the message.</param>
    /// <param name="what">What the folder is, with its article, for the message.</param>
    public static IResult? Confine(string key, object? value, string what, out string full)
    {
        full = "";
        string? folder = Text(value);
        if (string.IsNullOrWhiteSpace(folder))
        {
            return Refuse(key, "must be a folder name.");
        }
        string modelsRoot = Path.GetFullPath(RepoPaths.ModelsRoot());
        try
        {
            full = Path.GetFullPath(folder, modelsRoot);
        }
        catch (ArgumentException)
        {
            return Refuse(key, "is not a valid path.");
        }
        if (!PackageListing.IsUnder(full, modelsRoot))
        {
            return Refuse(key, $"is outside the models root; over HTTP {what} must be under it.");
        }
        return Directory.Exists(full) ? null : HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound,
            $"Extra[\"{key}\"]: '{folder}' is not a directory.", "invalid_request_error");
    }

    /// <summary>The string an <c>Extra</c> value holds, or null when it holds none.</summary>
    public static string? Text(object? value) => value switch
    {
        string text => text,
        JsonElement { ValueKind: JsonValueKind.String } element => element.GetString(),
        _ => null,
    };

    private static IResult Refuse(string key, string reason) =>
        HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, $"Extra[\"{key}\"] {reason}", "invalid_request_error");
}
