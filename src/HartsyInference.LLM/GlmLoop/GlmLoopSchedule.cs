using System.Text.Json;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>GLM-5.4's physical layer visits and first-pass DSA index sharing. One cache per visit, one set of weights per physical layer.</summary>
internal sealed class GlmLoopSchedule
{
    private readonly int[] _anchor;

    /// <summary>The repeated middle interval and its physical layer order.</summary>
    public LoopLayerPlan Plan { get; }

    /// <summary>Size of the current visit's causal window, including the query.</summary>
    public int Window { get; }

    /// <summary>Reads only the text decoder schedule. This does not validate the rest of the checkpoint.</summary>
    public GlmLoopSchedule(JsonElement config)
    {
        HfConfigFields root = new(config, "config", "GLM loop");
        HfConfigFields text = root.Object("text_config");
        if (root.OptionalString("model_type") != "glm_loop" || text.OptionalString("model_type") != "glm_loop_text")
            throw new InvalidDataException("Expected glm_loop with a glm_loop_text decoder.");
        int prelude = text.Int("loop_prelude_layers"), repeated = text.Int("loop_layers"), coda = text.Int("loop_coda_layers");
        int layers = text.Int("num_hidden_layers"), cycles = text.Int("loop_cycles");
        Window = text.Int("loop_swa_window");
        if (prelude < 0 || repeated < 1 || coda < 0 || cycles < 2 || Window < 1 || (long)prelude + repeated + coda != layers
            || (long)repeated * cycles + prelude + coda > 65536)
            throw new InvalidDataException("Invalid GLM loop partition, cycle count or attention window.");
        if (!config.GetProperty("text_config").TryGetProperty("indexer_types", out JsonElement types)
            || types.ValueKind != JsonValueKind.Array || types.GetArrayLength() != layers)
            throw new InvalidDataException("GLM loop requires one indexer_types entry per physical layer.");

        Plan = new LoopLayerPlan(prelude, prelude + repeated, cycles, layers);
        _anchor = new int[layers];
        for (int i = 0; i < layers; i++)
        {
            _anchor[i] = types[i].ValueKind == JsonValueKind.String ? types[i].GetString() switch
            {
                "full" => i,
                "shared" when i > 0 => _anchor[i - 1],
                _ => throw new InvalidDataException($"Invalid GLM loop indexer at layer {i}."),
            } : throw new InvalidDataException($"Expected a string at indexer_types[{i}].");
        }
    }

    /// <summary>Physical layer whose first visit selects this visit's sparse keys, even when the coda begins with a shared indexer.</summary>
    internal int Anchor(int slot) => _anchor[Plan.Order[slot]];

    /// <summary>Run one attention visit. The caller supplies normalized inputs and separate per-sequence caches.
    /// Selections live for one forward chunk and are indexed by the physical layer that owns the indexer.</summary>
    internal void Attend(int slot, DsaAttention attention, ReadOnlySpan<float> x, int tokens, int startPos,
        IReadOnlyList<DsaAttentionState> states, DsaKeySelection?[] selections, Span<float> output)
    {
        int physical = Plan.Order[slot];
        int anchor = Anchor(slot);
        bool replay = physical >= Plan.Start && physical < Plan.End && slot >= Plan.End;
        if (!replay && physical == anchor)
        {
            selections[anchor] = attention.ForwardSelected(x, tokens, startPos, states[slot], output);
            return;
        }
        DsaKeySelection rows = selections[anchor] ?? throw new InvalidOperationException($"Layer {anchor} has not selected any rows.");
        attention.ForwardSelected(x, tokens, startPos, states[slot], output, rows, replay ? states[physical] : null, replay ? Window : 0);
    }
}
