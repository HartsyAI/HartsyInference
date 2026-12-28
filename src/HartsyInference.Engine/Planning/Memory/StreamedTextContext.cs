using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Bounds shared by the CPU layer streaming loaders and their eager generation pipelines.</summary>
internal sealed record StreamedTextContext(string Name, string Family, int Window, int? CacheRows = null)
{
    internal void Validate(MemoryPolicy limits, TextRequest request)
    {
        if (!limits.AllowsStorage) throw new NotSupportedException($"{Name} layer streaming requires local storage reads.");
        if (limits.ExpertCacheRamBytes.HasValue) throw new NotSupportedException($"{Name} streams one expert at a time without a configurable cache.");
        TextService.RequireNoVideo(request);
        if (request.Messages.Any(static message => message.Images is { Count: > 0 }))
            throw new NotSupportedException($"{Name} layer streaming supports text input only.");
        if (request.PrefixCacheCapacityHint > (CacheRows ?? Window))
            throw new NotSupportedException($"{Name} prefix capacity cannot exceed {CacheRows ?? Window} tokens.");
        if (request.IsLoadOnly) return;
        if (Refusal(request.RawTokenIds?.Count ?? 1, request.ForcedTokenIds?.Count ?? request.MaxTokens) is string reason)
            throw new NotSupportedException(reason);
    }

    /// <summary>At the exact context limit streamed replay can omit the spare cache row. Keep any model-specific prompt and reply limit.</summary>
    internal string? Refusal(int prompt, int output)
    {
        long required = (long)prompt + output;
        return required <= Window ? null
            : $"Streamed {Name} needs {required} positions for {prompt} prompt tokens and {output} output tokens. "
                + $"This loader supports {Window}. Shorten the request by {required - Window} tokens.";
    }

    internal void CheckPrompt(TextRequest request, ILlmTokenizer tokenizer, IChatTemplate template)
    {
        if (request.RawTokenIds is not null || request.IsLoadOnly) return;
        bool raw = TextService.NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = TextService.BuildRequest(request, raw, tokenizer,
            TextService.ShouldInjectToolPrompt(request, raw, template), Family);
        int tokens = PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length;
        if (Refusal(tokens, generation.ForcedTokenIds?.Count ?? generation.MaxTokens) is string reason)
            throw new NotSupportedException(reason);
    }
}
