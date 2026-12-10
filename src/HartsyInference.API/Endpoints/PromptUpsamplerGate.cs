using HartsyInference.Engine.Features;

namespace HartsyInference.API.Endpoints;

/// <summary>Over HTTP the prompt upsampler is the family's own (<see cref="PromptUpsamplingStage.DefaultName"/>) or a folder under the models
/// root: the engine reads that folder and may write a converted copy of the weights into it.</summary>
internal static class PromptUpsamplerGate
{
    /// <summary>Replaces the request's upsampler folder with its full path under the models root. Returns the refusal to answer with, or null.</summary>
    public static IResult? Confine(NativeImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Request?.Extra is not { } given || !given.TryGetValue(RequestExtras.PromptUpsampler, out object? value))
        {
            return null;
        }
        if (RequestFolderGate.Text(value) is { } name
            && (string.IsNullOrWhiteSpace(name) || string.Equals(name.Trim(), PromptUpsamplingStage.DefaultName, StringComparison.OrdinalIgnoreCase)))
        {
            return null;
        }
        if (RequestFolderGate.Confine(RequestExtras.PromptUpsampler, value, "a prompt upsampler", out string full) is { } refused)
        {
            return refused;
        }
        Dictionary<string, object> extra = new(given, StringComparer.Ordinal) { [RequestExtras.PromptUpsampler] = full };
        request.Request = request.Request with { Extra = extra };
        return null;
    }
}
