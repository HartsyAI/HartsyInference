using System.ComponentModel;
using HartsyInference.Cli.Infra;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Shared sampler flags for text execution and its memory forecast.</summary>
public abstract class TextSamplingCliSettings : MemoryCliSettings
{
    private int? _seed;

    /// <summary>Sampling temperature; &lt;= 0 selects greedy decoding.</summary>
    [CommandOption("--temperature")]
    [Description("Sampling temperature. Set to 0 for greedy decoding or omit to use model defaults.")]
    public float? Temperature { get; init; }

    /// <summary>Nucleus sampling cutoff.</summary>
    [CommandOption("--top-p")]
    [Description("Nucleus (top-p) sampling cutoff; unset uses the model recommendation.")]
    public float? TopP { get; init; }

    /// <summary>RNG seed; &lt; 0 uses a reproducible default.</summary>
    [CommandOption("--seed")]
    [Description("RNG seed; negative uses a reproducible default.")]
    public int Seed { get => _seed ?? -1; init => _seed = value; }

    /// <summary>Top-K sampling cutoff; unset uses the model default.</summary>
    [CommandOption("--top-k")]
    [Description("Top-K sampling cutoff; unset uses the model default.")]
    public int? TopK { get; init; }

    /// <summary>Min-P sampling cutoff; unset uses the model default.</summary>
    [CommandOption("--min-p")]
    [Description("Min-P sampling cutoff; unset uses the model default.")]
    public float? MinP { get; init; }

    /// <summary>Repetition penalty; unset uses the model default.</summary>
    [CommandOption("--repetition-penalty")]
    [Description("Repetition penalty; unset uses the model default.")]
    public float? RepetitionPenalty { get; init; }

    /// <summary>Presence penalty (llama.cpp semantics); unset is off.</summary>
    [CommandOption("--presence-penalty")]
    [Description("Presence penalty: subtracted once from the logit of every token already generated (see --repeat-last-n). Unset is off.")]
    public float? PresencePenalty { get; init; }

    /// <summary>Frequency penalty (llama.cpp semantics); unset is off.</summary>
    [CommandOption("--frequency-penalty")]
    [Description("Frequency penalty: subtracted from a token's logit once for each time it was already generated (see " +
        "--repeat-last-n). Unset is off.")]
    public float? FrequencyPenalty { get; init; }

    /// <summary>How many of the latest generated tokens the repetition, presence and frequency penalties look at.</summary>
    [CommandOption("--repeat-last-n")]
    [Description("How many of the latest generated tokens the repetition, presence and frequency penalties see; negative (the default) " +
        "is all, 0 turns them off.")]
    public int? RepeatLastN { get; init; }

    /// <summary>Force CUDA-graph decode on; requires greedy sampling and an eligible dense GQA/RoPE model.</summary>
    /// <remarks>Forces --temperature to 0 if a positive temperature was also given.</remarks>
    [CommandOption("--graph-decode")]
    [Description("Request CUDA graph decoding with greedy sampling on eligible models and backends.")]
    public bool GraphDecode { get; init; }

    /// <summary>Request speculative decoding with greedy verification.</summary>
    [CommandOption("--speculative-decode")]
    [Description("Request speculative decoding on eligible models. Sets temperature to zero for greedy verification.")]
    public bool SpeculativeDecode { get; init; }

    /// <summary>Named or numeric reasoning effort. Unset uses the template default.</summary>
    [CommandOption("--reasoning-effort")]
    [Description("Reasoning effort (low, high, max or 1-100). Inkling 2 also accepts none, minimal, medium, xhigh and 0-0.99.")]
    public string? ReasoningEffort { get; init; }

    internal bool HasSamplingOptions => Temperature.HasValue || TopP.HasValue || _seed.HasValue || TopK.HasValue
        || MinP.HasValue || RepetitionPenalty.HasValue || PresencePenalty.HasValue || FrequencyPenalty.HasValue
        || RepeatLastN.HasValue || GraphDecode || SpeculativeDecode || ReasoningEffort is { Length: > 0 };

    internal bool ForcesGreedyTemperature => (GraphDecode || SpeculativeDecode) && Temperature is not <= 0f;

    /// <summary>Leave omitted cutoffs unset so the engine selects the checkpoint's own sampling defaults.</summary>
    internal void PutSampling(ParamState parameters)
    {
        parameters.PutIfSet("temperature", ForcesGreedyTemperature ? 0f : Temperature);
        parameters.PutIfSet("top-p", TopP);
        parameters.PutIfSet("top-k", TopK);
        parameters.PutIfSet("min-p", MinP);
        parameters.PutIfSet("repetition-penalty", RepetitionPenalty);
        parameters.PutIfSet("presence-penalty", PresencePenalty);
        parameters.PutIfSet("frequency-penalty", FrequencyPenalty);
        parameters.PutIfSet("repeat-last-n", RepeatLastN);
        parameters.PutIfSet("seed", Seed);
        parameters.Put("graph-decode", GraphDecode ? "true" : "false");
        if (SpeculativeDecode) parameters.Put("speculative-decode", "true");
        if (ReasoningEffort is { Length: > 0 } effort) parameters.Put("reasoning-effort", effort);
    }
}
