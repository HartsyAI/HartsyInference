using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>The joint head of a <c>clef2</c> GGUF as <see cref="ClefJointHead"/> reads it. The file stores the head under llama.cpp names (<c>dec.blk.N.*</c>, <c>decision.*</c>,
/// <c>token_types.weight</c>) with the attention projections split into q, k and v, its matrices at Q8_0 or BF16 and its three scalars already turned into the factors the head
/// uses (<c>decision.scales</c> = the two logit scales as <c>exp</c>, the residual gate as a sigmoid). This reads them back under the release's
/// <c>joint_head.safetensors</c> names, as host F32 (a dequantized copy of a quantized matrix: the head is 218 MB in BF16), and the factors as they are stored.
/// Blocks 0 to <c>routing_block_count</c> are the evidence (cross-attention) layers; the rest are the decoder layers.</summary>
internal sealed class ClefGgufHead : IDisposable
{
    private readonly List<Tensor> _owned = [];

    private ClefGgufHead(ClefJointHeadConfig config, Dictionary<string, Tensor> weights, float priorScale, float jointScale, float gate)
    {
        Config = config;
        Weights = weights;
        PriorScale = priorScale;
        JointScale = jointScale;
        Gate = gate;
    }

    /// <summary>The head's shape: hidden width from the trunk, the rest from the <c>clef2.decision.*</c> keys and the tensors.</summary>
    public ClefJointHeadConfig Config { get; }

    /// <summary>The tensors under the safetensors names, F32, owned by this object.</summary>
    public IReadOnlyDictionary<string, Tensor> Weights { get; }

    /// <summary>The factor <c>exp(min(prior_logit_scale, ln 100))</c> as the file stores it.</summary>
    public float PriorScale { get; }

    /// <summary>The factor <c>exp(min(joint_logit_scale, ln 100))</c> as the file stores it.</summary>
    public float JointScale { get; }

    /// <summary>The factor <c>sigmoid(residual_gate)</c> as the file stores it.</summary>
    public float Gate { get; }

    /// <summary>True when the file carries a Clef decision head.</summary>
    public static bool IsPresent(GgufMetadata metadata) =>
        string.Equals(metadata.GetString("clef2.decision.type"), "clef", StringComparison.Ordinal);

    /// <summary>Reads the head from a file's metadata and its tensors (<see cref="GgufModelLoader.LoadedGgufModel.Weights"/>: ggml shapes, matrices still packed).</summary>
    /// <exception cref="InvalidDataException">The file has no Clef decision head, or a tensor or key it needs is missing or the wrong shape.</exception>
    public static ClefGgufHead Read(GgufMetadata metadata, IReadOnlyDictionary<string, Tensor> ggufWeights)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentNullException.ThrowIfNull(ggufWeights);
        string? type = metadata.GetString("clef2.decision.type");
        if (!string.Equals(type, "clef", StringComparison.Ordinal))
        {
            throw new InvalidDataException($"The GGUF declares decision type '{type ?? "none"}', not 'clef'.");
        }
        int routing = Key(metadata, "routing_block_count"), layers = Key(metadata, "block_count"), heads = Key(metadata, "head_count");
        Dictionary<string, Tensor> t = GgufModelLoader.RelabelRank2ToPyTorchOrder(ggufWeights);
        int hidden = (int)Dim(t, "decision.hidden_norm.weight", 0), width = (int)Dim(t, "decision.field_norm.weight", 0);
        int feedforward = (int)Dim(t, "dec.blk.0.ffn_up.weight", 0);
        ClefJointHeadConfig config = new() { HiddenSize = hidden, Width = width, RoutingLayers = routing, Layers = layers, Heads = heads, Feedforward = feedforward };

        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        ClefGgufHead head;
        using (Tensor factors = Wide(t, "decision.scales"))
        {
            ReadOnlySpan<float> scales = factors.AsReadOnlySpan<float>();
            if (scales.Length != 3)
            {
                throw new InvalidDataException($"decision.scales has {scales.Length} values; the head needs 3 (prior scale, joint scale, residual gate).");
            }
            head = new(config, weights, scales[0], scales[1], scales[2]);
        }
        try
        {
            Visit(routing, layers, (from, to) => head.Copy(t, weights, from, to),
                (to, q, k, v) => head.Join(t, weights, to, q, k, v));
            return head;
        }
        catch
        {
            head.Dispose();
            throw;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _owned.Clear();
    }

    /// <summary>Walks the consumed projections in load order. Admission uses the same source names and joining order.</summary>
    internal static void Visit(int routing, int layers, Action<string, string> copy, Action<string, string, string, string> join)
    {
        void Plain(string from, string to)
        {
            copy(from + "weight", to + "weight");
            copy(from + "bias", to + "bias");
        }

        void Qkv(string from, string to)
        {
            foreach (string kind in new[] { "weight", "bias" })
                join(to + kind, from + "q." + kind, from + "k." + kind, from + "v." + kind);
        }

        for (int i = 0; i < routing; i++)
        {
            string b = $"dec.blk.{i}.", e = $"evidence_layers.{i}.";
            Qkv(b + "cross_attn_", e + "attention.in_proj_");
            Plain(b + "cross_attn_o.", e + "attention.out_proj.");
            Plain(b + "ffn_up.", e + "feedforward.0.");
            Plain(b + "ffn_down.", e + "feedforward.3.");
            Plain(b + "ffn_norm.", e + "feedforward_norm.");
            Plain(b + "cross_attn_norm_kv.", e + "memory_norm.");
            Plain(b + "cross_attn_norm.", e + "query_norm.");
        }
        for (int j = 0; j < layers; j++)
        {
            string b = $"dec.blk.{routing + j}.", l = $"layers.{j}.";
            Qkv(b + "attn_", l + "self_attn.in_proj_");
            Plain(b + "attn_o.", l + "self_attn.out_proj.");
            Qkv(b + "cross_attn_", l + "multihead_attn.in_proj_");
            Plain(b + "cross_attn_o.", l + "multihead_attn.out_proj.");
            Plain(b + "ffn_up.", l + "linear1.");
            Plain(b + "ffn_down.", l + "linear2.");
            Plain(b + "attn_norm.", l + "norm1.");
            Plain(b + "cross_attn_norm.", l + "norm2.");
            Plain(b + "ffn_norm.", l + "norm3.");
        }
        foreach ((string from, string to) in new[]
        {
            ("decision.field_norm.", "field_norm."), ("decision.hidden_norm.", "hidden_norm."), ("decision.option_norm.", "option_norm."),
            ("decision.option_summary_norm.", "option_summary_norm."), ("decision.scorer.", "residual_scorer.0."),
        })
        {
            Plain(from, to);
        }
        foreach ((string from, string to) in new[]
        {
            ("decision.proj_global.weight", "global_projection.weight"), ("decision.proj_memory.weight", "memory_projection.weight"),
            ("decision.proj_option_context.weight", "option_context_projection.weight"), ("decision.proj_option_lexical.weight", "option_lexical_projection.weight"),
            ("decision.proj_option_question.weight", "option_question_projection.weight"), ("decision.proj_question.weight", "question_projection.weight"),
            ("token_types.weight", "type_embedding.weight"),
        })
        {
            copy(from, to);
        }
        Plain("decision.scorer_out.", "residual_scorer.3.");
    }

    private void Copy(Dictionary<string, Tensor> t, Dictionary<string, Tensor> w, string from, string to)
    {
        Tensor weight = Wide(t, from);
        try
        {
            // The file stores the final [1, width] projection as a vector.
            if (from == "decision.scorer_out.weight")
                weight = weight.IntoShape(new TensorShape(1, weight.Shape.ElementCount));
            Add(w, to, weight);
        }
        catch
        {
            weight.Dispose();
            throw;
        }
    }

    /// <summary>Only the destination and a single widened piece are live at once. Register the destination before filling
    /// it so the head's normal rollback releases even a partially joined projection.</summary>
    private void Join(Dictionary<string, Tensor> t, Dictionary<string, Tensor> w, string to, string q, string k, string v)
    {
        TensorShape source = Require(t, q).Shape;
        if (source != Require(t, k).Shape || source != Require(t, v).Shape)
            throw new InvalidDataException($"The clef2 QKV projections for '{to}' have different shapes.");
        long[] shape = [.. Enumerable.Range(0, source.Rank).Select(i => source[i])];
        shape[0] = checked(shape[0] * 3);
        Tensor joined = new(new TensorShape(shape), DType.F32);
        Add(w, to, joined);
        Span<float> remaining = joined.AsSpan<float>();
        foreach (string name in new[] { q, k, v })
        {
            using Tensor piece = Wide(t, name);
            ReadOnlySpan<float> values = piece.AsReadOnlySpan<float>();
            values.CopyTo(remaining);
            remaining = remaining[values.Length..];
        }
    }

    private void Add(Dictionary<string, Tensor> w, string name, Tensor tensor)
    {
        _owned.Add(tensor);
        w[name] = tensor;
    }

    /// <summary>A copy of the tensor as F32 (a quantized matrix is dequantized).</summary>
    private static Tensor Wide(Dictionary<string, Tensor> t, string name)
    {
        Tensor source = Require(t, name);
        if (source.DType == DType.F32)
        {
            return HostMath.Tensor(source.AsReadOnlySpan<float>(), [.. Enumerable.Range(0, source.Shape.Rank).Select(i => source.Shape[i])]);
        }
        return source.DType.IsQuantized ? GgufDequantizer.Dequantize(source, DType.F32) : source.CastTo(DType.F32);
    }

    private static Tensor Require(Dictionary<string, Tensor> t, string name) =>
        t.TryGetValue(name, out Tensor? tensor) ? tensor : throw new InvalidDataException($"The clef2 GGUF has no tensor '{name}'.");

    private static long Dim(Dictionary<string, Tensor> t, string name, int axis) => Require(t, name).Shape[axis];

    private static int Key(GgufMetadata m, string key) =>
        m.ContainsKey($"clef2.decision.{key}") ? m.GetInteger($"clef2.decision.{key}") : throw new InvalidDataException($"The clef2 GGUF has no 'clef2.decision.{key}'.");
}
