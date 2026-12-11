using HartsyInference.Engine.Recipes.Video;

namespace HartsyInference.API.Endpoints;

/// <summary>Over HTTP a Duo run folder must lie under the models root (<see cref="RequestFolderGate"/>).</summary>
internal static class DuoRunFolderGate
{
    /// <summary>Replaces the request's run folder with its full path under the models root (a relative one is taken under it). Returns the
    /// 400 to answer with when the value is not a folder name under that root, the 404 when no such folder exists, else null. A message
    /// repeats the value as given, never the resolved server path.</summary>
    public static IResult? Confine(NativeVideoRequest request)
    {
        // The conversation marker skips the recipe's run-folder checks before the weights load; only the conversation route may set it.
        if (request.Request?.Extra is { } keys && keys.ContainsKey(DuoRecipePipeline.ConversationKey))
        {
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                $"Extra[\"{DuoRecipePipeline.ConversationKey}\"] belongs to the Duo conversation routes (/v1/native/duo/sessions); a video request "
                + "cannot set it.", "invalid_request_error");
        }
        if (request.Request?.Extra is null || !request.Request.Extra.TryGetValue(DuoRecipePipeline.RunFolderKey, out object? value))
        {
            return null;
        }
        if (RequestFolderGate.Confine(DuoRecipePipeline.RunFolderKey, value, "a run folder", out string full) is { } refused)
        {
            return refused;
        }
        Dictionary<string, object> extra = new(request.Request.Extra, StringComparer.Ordinal)
        {
            [DuoRecipePipeline.RunFolderKey] = full,
        };
        request.Request = request.Request with { Extra = extra };
        return null;
    }
}
