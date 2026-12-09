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

    // Qwen4-35B-A3B. Source: the Hugging Face model card Qwen/Qwen4-35B-A3B, "Best Practices" item 1 (README.md), which also lists
    // presence_penalty 0.0 (thinking) and 1.5 (non-thinking); the engine has no presence penalty, so that one is not applied.
    // generation_config.json carries the thinking values (temperature 1.0, top_p 0.95, top_k 20) and no min_p. repetition_penalty is 1.0 in both,
    // which is the engine's off. The card's output lengths (262,144 reasoning, 131,072 final) are limits, not a default MaxTokens.
    private static readonly Recommendation Qwen4 = new(
        Thinking: new Mode(Temperature: 1.0, TopP: 0.95, TopK: 20, MinP: 0.0, RepetitionPenalty: 1.0),
        NonThinking: new Mode(Temperature: 0.7, TopP: 0.80, TopK: 20, MinP: 0.0, RepetitionPenalty: 1.0));

    private static readonly Dictionary<string, Recommendation> ByArchitecture = new(StringComparer.Ordinal)
    {
        [SsmLanguageModel.Qwen4GgufArchitecture] = Qwen4,   // the GGUF architecture key: "qwen4exp", whatever the file is called
        [Qwen4TextModel.ModelType] = Qwen4,                 // the Hugging Face model_type: "qwen4_moe"
    };

    /// <summary>The architecture key of the model a slot has loaded, or null when it has none with a recommendation.</summary>
    internal static string? ArchitectureOf(TextDeviceSlot slot)
        => slot.SsmModel?.Architecture
            ?? (slot.HostReference is Qwen4TextModel ? Qwen4TextModel.ModelType : null)
            ?? slot.Model?.Architecture ?? slot.Looped?.Architecture ?? slot.TpCheckpoint?.Architecture;

    /// <summary>Whether the request renders in thinking mode. The chat templates read <see cref="TextRequest.EnableThinking"/> with an unset value
    /// meaning off, so the sampler uses the same reading as the prompt.</summary>
    internal static bool IsThinking(TextRequest request) => request.EnableThinking ?? false;

    /// <summary>The recommendation for <paramref name="architecture"/>, or null when it has none.</summary>
    internal static Recommendation? For(string? architecture)
        => architecture is not null && ByArchitecture.TryGetValue(architecture, out Recommendation? r) ? r : null;

    /// <summary>Fills each sampling field from the request, else the architecture's recommendation for the request's mode, else the generic default.</summary>
    internal static Resolved Resolve(TextRequest request, string? architecture)
    {
        Mode? mode = For(architecture) is { } r ? (IsThinking(request) ? r.Thinking : r.NonThinking) : null;
        return new Resolved(
            request.Temperature ?? mode?.Temperature ?? GenericTemperature,
            request.TopP ?? mode?.TopP ?? GenericTopP,
            request.TopK ?? mode?.TopK ?? 0,
            request.MinP ?? mode?.MinP ?? 0,
            request.RepetitionPenalty ?? mode?.RepetitionPenalty ?? 1.0);
    }
}
