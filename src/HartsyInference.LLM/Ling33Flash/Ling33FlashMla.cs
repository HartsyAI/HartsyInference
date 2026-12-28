using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>Ling-3.3-flash's compressed sparse multi-head latent attention on unpadded text sequences.</summary>
public sealed class Ling33FlashMla : IDisposable
{
    private readonly List<Tensor> _owned = [];
    private readonly DsaAttention _attention;
    private readonly int _capacity;
    private readonly int _keyWidth;

    /// <summary>Materializes one MLA layer. Position rows are shared by queries, keys and pooled selection.</summary>
    public Ling33FlashMla(IBackend backend, HfQuantCheckpoint checkpoint, JsonElement config, int layerIndex, int capacity)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        HfConfigFields root = new(config, "config", "Ling-3.3-flash");
        HfConfigFields text = root.Object("text_config");
        if (root.OptionalString("model_type") != "bailing_moe_v3_vl" || text.OptionalString("model_type") != "bailing_hybrid")
            throw new InvalidDataException("Ling-3.3-flash requires BailingMoeV3VL with bailing_hybrid text.");
        int[] kinds = text.Ints("layer_group_size");
        if (kinds.Length != text.Int("num_hidden_layers") || (uint)layerIndex >= kinds.Length || kinds[layerIndex] != 0)
            throw new ArgumentException("Expected an MLA layer index.", nameof(layerIndex));
        if (capacity < 1 || capacity > text.Int("max_position_embeddings"))
            throw new ArgumentOutOfRangeException(nameof(capacity));
        if (!text.Bool("rope_interleave", false) || !text.Bool("indexer_rope_interleave", false)
            || !text.Bool("index_weighted_pooling", false) || text.OptionalString("index_k_norm_type") != "LayerNorm"
            || text.OptionalString("gated_attention_proj_granularity_type") != "head_wise"
            || text.Bool("use_qkv_bias", false) || text.Bool("use_bias", false)
            || (config.GetProperty("text_config").TryGetProperty("rope_scaling", out JsonElement scale)
                && scale.ValueKind != JsonValueKind.Null))
            throw new NotSupportedException("Expected Ling's weighted pool, interleaved plain RoPE and head-wise output gate.");

        DsaAttentionSettings s = new()
        {
            Dim = text.Int("hidden_size"), Heads = text.Int("num_attention_heads"),
            QLoraRank = text.Int("q_lora_rank"), KvLoraRank = text.Int("kv_lora_rank"),
            QkNopeDim = text.Int("qk_nope_head_dim"), QkRopeDim = text.Int("qk_rope_head_dim"),
            VDim = text.Int("v_head_dim"), NormEps = (float)text.Double("rms_norm_eps"),
            Window = 0, GateFromHidden = true, HeadWiseGate = true,
        };
        s.Validate();
        _capacity = capacity;
        IRopeRowSource rope = DeepSeekV41RopeTable.Build(s.QkRopeDim, capacity, text.Double("rope_theta"), scaling: null);
        string prefix = $"model.layers.{layerIndex}.attention.";
        Tensor Read(string suffix, TensorShape shape)
        {
            string name = prefix + suffix;
            if (!checkpoint.Weights.TryGetValue(name, out HfQuantWeight? entry) || entry.Shape != shape)
                throw new InvalidDataException($"Expected '{name}' of shape {shape}.");
            Tensor value = checkpoint.DequantizeF32(name);
            _owned.Add(value);
            return value;
        }

        try
        {
            Ling33FlashSelector selector = new(backend, s, rope, text, Read);
            _keyWidth = selector.KeyWidth;
            DsaAttentionWeights weights = new()
            {
                QA = Read("q_a_proj.weight", new(s.QLoraRank, s.Dim)),
                QANorm = Read("q_a_layernorm.weight", new(s.QLoraRank)),
                QB = Read("q_b_proj.weight", new(s.Heads * s.QkHeadDim, s.QLoraRank)),
                KvA = Read("kv_a_proj_with_mqa.weight", new(s.LatentDim, s.Dim)),
                KvANorm = Read("kv_a_layernorm.weight", new(s.KvLoraRank)),
                KvB = Read("w_kc", new(s.Heads, s.QkNopeDim, s.KvLoraRank)),
                ValueExpansion = Read("w_vc", new(s.Heads, s.KvLoraRank, s.VDim)),
                OGate = Read("g_proj.weight", new(s.Heads, s.Dim)),
                WoB = Read("dense.weight", new(s.Dim, s.Heads * s.VDim)),
            };
            _attention = new DsaAttention(backend, s, weights, rope, selector);
        }
        catch
        {
            foreach (Tensor tensor in _owned) tensor.Dispose();
            throw;
        }
    }

    /// <summary>Allocates empty latent, raw index key and pool gate caches for one sequence.</summary>
    public DsaAttentionState CreateState() => new(_capacity, _attention.Settings, _keyWidth);

    /// <summary>Appends normalized hidden rows and writes attention deltas before the residual addition.</summary>
    public void Forward(ReadOnlySpan<float> input, int tokens, DsaAttentionState state, Span<float> output) =>
        _attention.Forward(input, tokens, state.Length, state, output);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_owned.Count == 0) return;
        _attention.Dispose();
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _owned.Clear();
    }
}
