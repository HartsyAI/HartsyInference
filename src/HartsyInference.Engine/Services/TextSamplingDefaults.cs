using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Engine.Services;

/// <summary>The sampling a model's authors recommend, per architecture and per thinking mode. A request value that is set always wins; a value
/// left null takes the architecture's recommendation for the mode the request renders in, and an architecture with no entry takes the generic
/// engine defaults. Declared once here, so every route that builds the sampler (single device, layer split, host reference, streaming) agrees.</summary>
internal static class TextSamplingDefaults
{
    /// <summary>Temperature of a request, on a model with no recommendation, that sets none.</summary>
    internal const double GenericTemperature = 0.7;

    /// <summary>Top-P of a request, on a model with no recommendation, that sets none.</summary>
    internal const double GenericTopP = 0.95;

    /// <summary>One mode's recommended settings. A null filter is off.</summary>
    internal sealed record Mode(double Temperature, double TopP, int? TopK = null, double? MinP = null, double? RepetitionPenalty = null);

    /// <summary>The recommendation for an architecture: its thinking and non-thinking modes.</summary>
    internal sealed record Recommendation(Mode Thinking, Mode NonThinking);

    /// <summary>The settings a request samples with, every field filled.</summary>
    internal readonly record struct Resolved(double Temperature, double TopP, int TopK, double MinP, double RepetitionPenalty);

    // The Qwen4-35B-A3B model card's "Best Practices"; its presence_penalty is left to the request, since defaulting it would move seeded outputs.
    private static readonly Recommendation Qwen4 = new(
        Thinking: new Mode(Temperature: 1.0, TopP: 0.95, TopK: 20, MinP: 0.0, RepetitionPenalty: 1.0),
        NonThinking: new Mode(Temperature: 0.7, TopP: 0.80, TopK: 20, MinP: 0.0, RepetitionPenalty: 1.0));

    private static readonly Mode Inkling2 = new(Temperature: 1.0, TopP: 1.0, TopK: 50, MinP: 0.0, RepetitionPenalty: 1.0);

    private static readonly Dictionary<string, Recommendation> ByArchitecture = new(StringComparer.Ordinal)
    {
        [LLM.Inkling2.Inkling2Config.Architecture] = new(Inkling2, Inkling2),
        [SsmLanguageModel.Qwen4GgufArchitecture] = Qwen4,   // the GGUF architecture key: "qwen4exp", whatever the file is called
        [Qwen4TextModel.ModelType] = Qwen4,                 // the Hugging Face model_type: "qwen4_moe"
    };

    // Kept apart from the recommendations: a family that gets a sampling recommendation does not start thinking by default with it.
    private static readonly HashSet<string> ThinkingByDefault = new(StringComparer.Ordinal)
    {
        LLM.Inkling2.Inkling2Config.Architecture,
        SsmLanguageModel.Qwen4GgufArchitecture,
        Qwen4TextModel.ModelType,
    };

    /// <summary>The architecture key of the model a slot has loaded, or null when it has none with a recommendation.</summary>
    internal static string? ArchitectureOf(TextDeviceSlot slot)
        => slot.SsmModel?.Architecture
            ?? (slot.HostReference is Qwen4TextModel ? Qwen4TextModel.ModelType : null)
            ?? slot.Model?.Architecture ?? slot.Looped?.Architecture ?? slot.Inkling2?.Architecture ?? slot.TpCheckpoint?.Architecture;

    /// <summary>Whether a request that sets neither a thinking switch nor an effort renders in thinking mode on
    /// <paramref name="architecture"/>. Qwen4 and Inkling 2 default to <c>high</c>.</summary>
    internal static bool ThinksByDefault(string? architecture) => architecture is not null && ThinkingByDefault.Contains(architecture);

    /// <summary>Whether the request renders in thinking mode: its switch when set, else thinking when it names an effort (the encoders
    /// read an effort as asking for
    /// thinking), else the architecture's default. The sampler reads the mode the prompt renders in.</summary>
    internal static bool IsThinking(TextRequest request, string? architecture = null) =>
        request.EnableThinking ?? (request.InklingReasoningEffort is double level
            ? level > 0 : request.ReasoningEffort is not null || ThinksByDefault(architecture));

    /// <summary>The request with its unset thinking switch filled in for an architecture that thinks by default, so every route that
    /// renders it (text, image) agrees. A switch or effort the request sets is kept.</summary>
    internal static TextRequest WithDefaultThinking(TextRequest request, string? architecture) =>
        request.EnableThinking is null && request.ReasoningEffort is null && request.InklingReasoningEffort is null &&
            ThinksByDefault(architecture) ? request with { EnableThinking = true } : request;

    /// <summary>The recommendation for <paramref name="architecture"/>, or null when it has none.</summary>
    internal static Recommendation? For(string? architecture)
        => architecture is not null && ByArchitecture.TryGetValue(architecture, out Recommendation? r) ? r : null;

    /// <summary>Fills each sampling field from the request, else the architecture's recommendation for the request's mode, else the generic default.</summary>
    internal static Resolved Resolve(TextRequest request, string? architecture)
    {
        Mode? mode = For(architecture) is { } r ? (IsThinking(request, architecture) ? r.Thinking : r.NonThinking) : null;
        return new Resolved(
            request.Temperature ?? mode?.Temperature ?? GenericTemperature,
            request.TopP ?? mode?.TopP ?? GenericTopP,
            request.TopK ?? mode?.TopK ?? 0,
            request.MinP ?? mode?.MinP ?? 0,
            request.RepetitionPenalty ?? mode?.RepetitionPenalty ?? 1.0);
    }
}
