using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>The grouped sigmoid router and streamed expert FFN in a sparse Ling-3.3-flash layer.
/// The caller keeps the checkpoint alive for the selected routed experts.</summary>
public sealed class Ling33FlashExperts : IDisposable
{
    private readonly Dictionary<string, Tensor> _resident = [];
    private readonly int _hidden;

    /// <summary>Shared MoE path, also used to inspect the selected experts in the layer tests.</summary>
    internal MoeFeedForward FeedForward { get; }

    /// <summary>Loads the router and shared expert. Routed matrices are expanded only when selected.</summary>
    public Ling33FlashExperts(HfQuantCheckpoint checkpoint, JsonElement config, int layerIndex)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        HfConfigFields root = new(config, "config", "Ling-3.3-flash");
        HfConfigFields text = root.Object("text_config");
        if (root.OptionalString("model_type") != "bailing_moe_v3_vl" || text.OptionalString("model_type") != "bailing_hybrid")
            throw new InvalidDataException("Expected BailingMoeV3VL with bailing_hybrid text.");
        int layers = text.Int("num_hidden_layers");
        if (layerIndex < text.Int("first_k_dense_replace") || layerIndex >= layers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        if (text.OptionalString("score_function") != "sigmoid" || !text.Bool("norm_topk_prob", false)
            || text.Bool("use_power_adaptive_activation", false) || text.Bool("use_latent_moe", false)
            || text.OptionalString("hidden_act") != "silu" || text.Int("num_shared_experts") != 1)
            throw new NotSupportedException("Expected Ling's sigmoid router, direct SwiGLU experts and one shared expert.");
        int[] routed = text.Ints("expert_swiglu_limit_list"), shared = text.Ints("share_expert_swiglu_limit_list");
        if (routed.Length != layers || shared.Length != layers || routed[layerIndex] < 0 || routed[layerIndex] != shared[layerIndex])
            throw new NotSupportedException("Ling's shared and routed expert activation limits must agree.");
        int limit = routed[layerIndex];
        _hidden = text.Int("hidden_size");
        MoeConfig moe = new()
        {
            NumExperts = text.Int("num_experts"), NumExpertsPerTok = text.Int("num_experts_per_tok"),
            MoeIntermediateSize = text.Int("moe_intermediate_size"),
            SharedExpertIntermediateSize = text.Int("moe_shared_expert_intermediate_size"),
            ExpertGroupCount = text.Int("n_group"), ExpertGroupUsedCount = text.Int("topk_group"),
            RoutedScalingFactor = (float)text.Double("routed_scaling_factor"), Scoring = MoeScoring.Sigmoid,
            NormTopKProb = true, RenormConvention = RenormConvention.AddEpsilon, RenormEpsilon = 1e-20f,
            Activation = limit > 0 ? ActivationKind.SwigluPostClamped : ActivationKind.Silu,
            ClampSharedExpert = true, SwigluLimit = limit,
        };
        int inner = moe.MoeIntermediateSize, sharedWidth = moe.SharedExpertIntermediateSize;
        if (_hidden < 1 || inner < 1 || sharedWidth < 1 || moe.NumExperts < 2 || moe.ExpertGroupCount < 1
            || moe.NumExperts % moe.ExpertGroupCount != 0 || moe.NumExperts / moe.ExpertGroupCount < 2
            || moe.ExpertGroupUsedCount < 1 || moe.ExpertGroupUsedCount > moe.ExpertGroupCount
            || moe.NumExpertsPerTok < 2 || moe.NumExpertsPerTok > moe.NumExperts / moe.ExpertGroupCount * moe.ExpertGroupUsedCount)
            throw new InvalidDataException("Ling's expert groups or projection dimensions are invalid.");

        string prefix = $"model.layers.{layerIndex}";
        string block = prefix + ".mlp.";
        Tensor Read(string name, TensorShape shape)
        {
            string key = block + name;
            if (!checkpoint.Weights.TryGetValue(key, out HfQuantWeight? entry) || entry.Shape != shape)
                throw new InvalidDataException($"Expected '{key}' of shape {shape}.");
            return checkpoint.DequantizeF32(key);
        }
        Tensor GateUp(int expert)
        {
            using Tensor gate = Read($"experts.{expert}.gate_proj.weight", new(inner, _hidden));
            using Tensor up = Read($"experts.{expert}.up_proj.weight", new(inner, _hidden));
            Tensor packed = new(new TensorShape(2L * inner, _hidden), DType.F32);
            gate.AsReadOnlySpan<float>().CopyTo(packed.AsSpan<float>());
            up.AsReadOnlySpan<float>().CopyTo(packed.AsSpan<float>()[(int)gate.ElementCount..]);
            return packed;
        }

        try
        {
            _resident[block + "gate.weight"] = Read("gate.weight", new(moe.NumExperts, _hidden));
            _resident[block + "gate.e_score_correction_bias"] = Read("gate.expert_bias", new(moe.NumExperts));
            _resident[block + "shared_expert.gate_proj.weight"] = Read("shared_experts.gate_proj.weight", new(sharedWidth, _hidden));
            _resident[block + "shared_expert.up_proj.weight"] = Read("shared_experts.up_proj.weight", new(sharedWidth, _hidden));
            _resident[block + "shared_expert.down_proj.weight"] = Read("shared_experts.down_proj.weight", new(_hidden, sharedWidth));
            FeedForward = new MoeFeedForward(moe, _hidden, lowVram: false);
            FeedForward.LoadStreamedExperts(_resident, prefix, GateUp,
                expert => Read($"experts.{expert}.down_proj.weight", new(_hidden, inner)));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Returns an owned F32 FFN result for normalized input <c>[1, tokens, hidden]</c>.</summary>
    public Tensor Forward(IBackend backend, Tensor input)
    {
        ObjectDisposedException.ThrowIf(_resident.Count == 0, this);
        if (input.DType != DType.F32 || input.Shape.Rank != 3 || input.Shape[0] != 1 || input.Shape[1] < 1 || input.Shape[2] != _hidden)
            throw new ArgumentException($"Expected F32 [1, tokens, {_hidden}].", nameof(input));
        return FeedForward.Forward(backend, input, checked((int)input.Shape[1]));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (Tensor tensor in _resident.Values) tensor.Dispose();
        _resident.Clear();
    }
}
