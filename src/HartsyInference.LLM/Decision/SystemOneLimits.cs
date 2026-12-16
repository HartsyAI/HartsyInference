namespace HartsyInference.LLM.Decision;

/// <summary>The model-specific limits <see cref="SystemOneRequest"/> checks a <c>/v1/systemone</c> body against.</summary>
internal sealed record SystemOneLimits
{
    /// <summary>Most questions one request may carry.</summary>
    public required int MaxQuestions { get; init; }

    /// <summary>Most options one question may offer to a single read.</summary>
    public required int MaxCandidatesPerRead { get; init; }

    /// <summary>The two boolean options in score order.</summary>
    public required string[] NoulOptions { get; init; }

    /// <summary>The only <c>read_kwargs.decision_attention_layout</c> a request may name.</summary>
    public required string AttentionLayout { get; init; }

    /// <summary>Most options each question type (<c>choice</c>, <c>score</c>, <c>noul</c>) allows.</summary>
    public required IReadOnlyDictionary<string, int> MaxOptions { get; init; }
}
