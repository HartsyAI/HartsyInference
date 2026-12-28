namespace HartsyInference.ModelAssets.Gguf.KeyMappers;

/// <summary>Maps Muse Glimmer GGUF projections and the distinct pre- and post-FFN norms.</summary>
public sealed class MuseGlimmerKeyMapper : IGgufKeyMapper
{
    private readonly LlamaKeyMapper _llama = new();

    public string Architecture => "muse-glimmer";

    public bool MatchesByKeys(IEnumerable<string> tensorNames) => false;

    public string? MapKey(string ggufKey)
    {
        if (!ggufKey.StartsWith("blk.", StringComparison.Ordinal)) return _llama.MapKey(ggufKey);
        int separator = ggufKey.IndexOf('.', 4);
        if (separator < 0) return null;
        string? suffix = ggufKey.AsSpan(separator + 1) switch
        {
            "attn_gate.weight" => "self_attn.gate_proj.weight",
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            _ => null,
        };
        return suffix is null ? _llama.MapKey(ggufKey) : $"model.layers.{ggufKey[4..separator]}.{suffix}";
    }
}
