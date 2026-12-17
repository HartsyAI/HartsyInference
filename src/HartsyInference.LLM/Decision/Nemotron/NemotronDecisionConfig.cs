using HartsyInference.Core.Backends.Attention;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Decision.Nemotron;

/// <summary>What <c>config.json</c> and <c>decision.json</c> of an NVIDIA Nemotron Decision release say: the Ministral-3 trunk (read bidirectionally)
/// and the decision contract (labels, readout and state-end tokens, calibration temperatures, request limits).</summary>
public sealed record NemotronDecisionConfig
{
    /// <summary>The attention layout this runtime reads: each question gets its own sequence of the shared state plus that question.</summary>
    public const string OwnQuestionLayout = "state_sees_own_question";

    /// <summary>The architecture name in <c>config.json</c>.</summary>
    public const string Architecture = "NemotronForDecision";

    /// <summary>The trunk the decisions are read from.</summary>
    public required TransformerConfig Trunk { get; init; }

    /// <summary>Position past which Ministral 3 scales each query by <c>1 + beta * ln(1 + floor(pos / this))</c> (<c>original_max_position_embeddings</c>); a read of this many tokens or fewer is unscaled.</summary>
    public required int UnscaledPositions { get; init; }

    /// <summary>Token id whose hidden state is read (the trained mask, <c>readout_token_id</c>).</summary>
    public required int ReadoutTokenId { get; init; }

    /// <summary>Token id that closes the shared state (<c>state_end_token_id</c>).</summary>
    public required int StateEndTokenId { get; init; }

    /// <summary>Candidate labels by question type (<c>choice</c>, <c>score</c>, <c>noul</c>); option <c>i</c> is scored by label <c>i</c>.</summary>
    public required IReadOnlyDictionary<string, string[]> Labels { get; init; }

    /// <summary>Logit temperature by question type; the scores are divided by it before the softmax.</summary>
    public required IReadOnlyDictionary<string, double> Temperature { get; init; }

    /// <summary>The two boolean options in score order (<c>false</c>, <c>true</c>).</summary>
    public required string[] NoulOptions { get; init; }

    /// <summary>Most questions one request may carry.</summary>
    public int MaxQuestions { get; init; } = 512;

    /// <summary>Most tokens one read may hold; a longer read is rejected, never truncated.</summary>
    public int MaxInputTokens { get; init; } = 131_072;

    /// <summary>Most candidate labels one read may score.</summary>
    public int MaxCandidatesPerRead { get; init; } = 1_024;

    /// <summary>The layout of <c>decision.json</c>'s default.</summary>
    public string AttentionLayout { get; init; } = OwnQuestionLayout;

    /// <summary>The limits a request is validated against: one option per label of its type.</summary>
    internal SystemOneLimits SystemOneLimits => new()
    {
        MaxQuestions = MaxQuestions, MaxCandidatesPerRead = MaxCandidatesPerRead, NoulOptions = NoulOptions, AttentionLayout = OwnQuestionLayout,
        MaxOptions = Labels.ToDictionary(static kv => kv.Key, static kv => kv.Value.Length, StringComparer.Ordinal),
    };

    /// <summary>Reads the two files' text.</summary>
    /// <exception cref="HartsyInferenceException">A field is missing, or the config is not a bidirectional Ministral-3 decision model.</exception>
    public static NemotronDecisionConfig FromJson(string configJson, string decisionJson)
    {
        using JsonDocument configDoc = JsonDocument.Parse(configJson);
        using JsonDocument decisionDoc = JsonDocument.Parse(decisionJson);
        JsonElement root = configDoc.RootElement;
        HfConfigFields c = new(root, "config", "Nemotron Decision");
        if (root.TryGetProperty("architectures", out JsonElement arch) && arch.ValueKind == JsonValueKind.Array
            && !arch.EnumerateArray().Any(a => a.GetString() == Architecture))
            throw new HartsyInferenceException($"Nemotron Decision config: architectures must name {Architecture}.");
        if (c.OptionalString("model_type") != "ministral3")
            throw new HartsyInferenceException("Nemotron Decision config: model_type must be ministral3.");
        if (c.Bool("is_causal", true))
            throw new HartsyInferenceException("Nemotron Decision config: is_causal must be false (the trunk reads every position of a sequence).");
        if (root.TryGetProperty("sliding_window", out JsonElement sliding) && sliding.ValueKind != JsonValueKind.Null)
            throw new HartsyInferenceException("Nemotron Decision config: sliding_window is not supported.");

        HfConfigFields rope = c.Object("rope_parameters");
        if (rope.OptionalString("rope_type") != "yarn")
            throw new HartsyInferenceException("Nemotron Decision config: rope_parameters.rope_type must be yarn.");
        double factor = rope.Double("factor");
        double original = rope.Double("original_max_position_embeddings");
        // HF's attention factor for YaRN with mscale and mscale_all_dim set is mscale(factor, m) / mscale(factor, m_all), which is 1 when they are equal.
        double attentionFactor = rope.Double("mscale", 0) > 0 && rope.Double("mscale_all_dim", 0) > 0
            ? YarnMscale(factor, rope.Double("mscale")) / YarnMscale(factor, rope.Double("mscale_all_dim")) : YarnMscale(factor, 1);
        int hidden = c.Int("hidden_size");
        int heads = c.Int("num_attention_heads");
        TransformerConfig trunk = new()
        {
            HiddenSize = hidden,
            NumLayers = c.Int("num_hidden_layers"),
            NumHeads = heads,
            NumKvHeads = c.Int("num_key_value_heads", heads),
            HeadDim = c.Int("head_dim", hidden / heads),
            IntermediateSize = c.Int("intermediate_size"),
            VocabSize = c.Int("vocab_size"),
            MaxPositionEmbeddings = c.Int("max_position_embeddings", 262_144),
            RopeTheta = (float)rope.Double("rope_theta"),
            RmsNormEps = (float)c.Double("rms_norm_eps", 1e-5),
            AttentionBias = c.Bool("attention_bias", false),
            TieWordEmbeddings = c.Bool("tie_word_embeddings", false),
            QkNorm = false,
            Bidirectional = true,
            AttentionNumerics = AttentionNumerics.F16Saturating,
            RopeScaling = new RopeScaling
            {
                Type = RopeScalingType.Yarn, Factor = factor, OriginalContextLength = original,
                BetaFast = rope.Double("beta_fast", 32), BetaSlow = rope.Double("beta_slow", 1),
                TruncateYarnCorrectionRange = true, AttentionFactor = attentionFactor,
            },
        };

        JsonElement d = decisionDoc.RootElement;
        HfConfigFields dec = new(d, "decision", "Nemotron Decision");
        JsonElement labelsElement = d.GetProperty("labels");
        Dictionary<string, string[]> labels = [];
        foreach (JsonProperty p in labelsElement.EnumerateObject())
            labels[p.Name] = [.. p.Value.EnumerateArray().Select(static e => e.GetString()!)];
        foreach (string kind in new[] { "choice", "score", "noul" })
        {
            if (!labels.TryGetValue(kind, out string[]? l) || l.Length == 0 || l.Distinct(StringComparer.Ordinal).Count() != l.Length)
                throw new HartsyInferenceException($"Nemotron Decision decision.json: labels.{kind} is missing or has a duplicate.");
        }
        Dictionary<string, double> temperature = new() { ["choice"] = 1, ["score"] = 1, ["noul"] = 1 };
        if (d.TryGetProperty("temperature", out JsonElement t))
        {
            foreach (JsonProperty p in t.EnumerateObject()) temperature[p.Name] = p.Value.GetDouble();
        }
        foreach ((string kind, double value) in temperature)
        {
            if (!double.IsFinite(value) || value <= 0) throw new HartsyInferenceException($"Nemotron Decision decision.json: temperature.{kind} must be positive.");
        }
        string[] noul = d.TryGetProperty("noul_options", out JsonElement n) ? [.. n.EnumerateArray().Select(static e => e.GetString()!)] : ["false", "true"];
        if (!noul.SequenceEqual(["false", "true"]))
            throw new HartsyInferenceException("Nemotron Decision decision.json: noul_options must be false, true in that order.");
        int readout = dec.Int("readout_token_id", 100);
        int stateEnd = dec.OptionalInt("state_end_token_id") ?? c.OptionalInt("state_end_token_id")
            ?? throw new HartsyInferenceException("Nemotron Decision decision.json: state_end_token_id is required.");
        if (stateEnd == readout) throw new HartsyInferenceException("Nemotron Decision decision.json: state_end_token_id must differ from readout_token_id.");

        string layout = dec.OptionalString("decision_attention_layout") ?? OwnQuestionLayout;
        if (layout != OwnQuestionLayout)
            throw new HartsyInferenceException($"Nemotron Decision decision.json: decision_attention_layout '{layout}' is not supported; this runtime reads {OwnQuestionLayout} only (the packed layouts need block attention masks and per-block positions).");

        return new NemotronDecisionConfig
        {
            Trunk = trunk,
            UnscaledPositions = (int)original,
            ReadoutTokenId = readout,
            StateEndTokenId = stateEnd,
            Labels = labels,
            Temperature = temperature,
            NoulOptions = noul,
            MaxQuestions = dec.Int("max_questions", 512),
            MaxInputTokens = dec.Int("max_input_tokens", 131_072),
            MaxCandidatesPerRead = dec.Int("max_candidates_per_read", 1_024),
            AttentionLayout = layout,
        };
    }

    private static double YarnMscale(double scale, double mscale) => scale <= 1 ? 1.0 : 0.1 * mscale * Math.Log(scale) + 1.0;
}
