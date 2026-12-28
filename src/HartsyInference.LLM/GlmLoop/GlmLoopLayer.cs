using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>One shared physical layer. The schedule assigns cache and index selection per visit.</summary>
internal sealed class GlmLoopLayer : IDisposable
{
    private readonly GlmLoopTextConfig _config;
    private readonly IBackend _backend;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _inputNorm, _postNorm;
    private readonly Tensor? _gate, _up, _down;
    private readonly MoeFeedForward? _moe;
    private readonly DsaAttention _attention;

    public GlmLoopLayer(IBackend backend, GlmLoopTextConfig config, int layer, IModelWeightSource source, IRopeRowSource rope,
        CancellationToken cancel = default)
    {
        _config = config;
        _backend = backend;
        DsaAttentionSettings a = config.Attention;
        string block = $"model.language_model.layers.{layer}";
        string prefix = $"{block}.self_attn.";
        Tensor Read(string name, params long[] shape)
        {
            cancel.ThrowIfCancellationRequested();
            // MoeFeedForward converts its router to F32 internally. Own the widened copy here along with the norms.
            bool widen = shape.Length == 1 || name.EndsWith(".mlp.gate.weight", StringComparison.Ordinal);
            Tensor value = widen ? WeightReads.ReadF32(source, name) : source.Read(name);
            _owned.Add(value);
            if (shape.Length != 0 && value.Shape != new TensorShape(shape))
                throw new InvalidDataException($"GLM loop tensor {name} has shape {value.Shape}, expected [{string.Join(", ", shape)}].");
            return value;
        }

        try
        {
            _inputNorm = Read($"{block}.input_layernorm.weight", a.Dim);
            _postNorm = Read($"{block}.post_attention_layernorm.weight", a.Dim);
            bool ownsIndex = config.Schedule.Anchor(config.Schedule.Plan.FirstSlot(layer)) == layer;
            // The attention constructor folds this projection into independent per-head matrices.
            using Tensor kvB = source.Read(prefix + "kv_b_proj.weight");
            DsaAttentionWeights weights = new()
            {
                QA = Read(prefix + "q_a_proj.weight"),
                QANorm = Read(prefix + "q_a_layernorm.weight", a.QLoraRank),
                QB = Read(prefix + "q_b_proj.weight"),
                KvA = Read(prefix + "kv_a_proj_with_mqa.weight"),
                KvANorm = Read(prefix + "kv_a_layernorm.weight", a.KvLoraRank),
                KvB = kvB,
                WoB = Read(prefix + "o_proj.weight"),
                Indexer = ownsIndex ? new DsaIndexerWeights
                {
                    WqB = Read(prefix + "indexer.wq_b.weight"),
                    Wk = Read(prefix + "indexer.wk.weight"),
                    KeyNormWeight = Read(prefix + "indexer.k_norm.weight", a.Indexer!.HeadDim),
                    KeyNormBias = Read(prefix + "indexer.k_norm.bias", a.Indexer.HeadDim),
                    WeightsProj = Read(prefix + "indexer.weights_proj.weight"),
                } : null,
            };
            _attention = ownsIndex ? new DsaAttention(backend, a, weights, rope, rope)
                : new DsaAttention(backend, a with { Indexer = null }, weights, rope, SharedSelection.Instance);
            string mlp = $"{block}.mlp.";
            if (layer < config.DenseLayers)
            {
                _gate = Read(mlp + "gate_proj.weight", config.Intermediate, a.Dim);
                _up = Read(mlp + "up_proj.weight", config.Intermediate, a.Dim);
                _down = Read(mlp + "down_proj.weight", a.Dim, config.Intermediate);
                return;
            }

            MoeConfig moe = config.Experts;
            Dictionary<string, Tensor> routed = new(StringComparer.Ordinal)
            {
                [mlp + "gate.weight"] = Read(mlp + "gate.weight", moe.NumExperts, a.Dim),
                [mlp + "gate.e_score_correction_bias"] = Read(mlp + "gate.e_score_correction_bias", moe.NumExperts),
            };
            foreach (string projection in new[] { "gate_proj.weight", "up_proj.weight", "down_proj.weight" })
            {
                int inner = moe.SharedExpertIntermediateSize;
                bool down = projection == "down_proj.weight";
                routed[mlp + "shared_expert." + projection] = Read(mlp + "shared_experts." + projection, down ? a.Dim : inner, down ? inner : a.Dim);
                for (int i = 0; i < moe.NumExperts; i++)
                {
                    string name = $"{mlp}experts.{i}.{projection}";
                    routed[name] = Read(name);
                }
            }
            _moe = new MoeFeedForward(moe, a.Dim, lowVram: false);
            _moe.LoadWeights(routed, block, _owned);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Apply attention and feed-forward residuals to an F32 [tokens, hidden] stream.</summary>
    public void Forward(Tensor stream, int slot, int startPos, DsaAttentionState[] states, DsaKeySelection?[] selections,
        CancellationToken cancel = default)
    {
        int tokens = (int)stream.Shape[0];
        int hidden = _config.Attention.Dim;
        using Tensor norm = new(stream.Shape, DType.F32);
        using Tensor attended = new(stream.Shape, DType.F32);
        using Tensor residual = new(stream.Shape, DType.F32);
        _backend.RmsNorm(norm, stream, _inputNorm, _config.Attention.NormEps);
        _config.Schedule.Attend(slot, _attention, norm.AsReadOnlySpan<float>(), tokens, startPos, states, selections, attended.AsSpan<float>());
        cancel.ThrowIfCancellationRequested();
        _backend.Add(residual, stream, attended);
        _backend.RmsNorm(norm, residual, _postNorm, _config.Attention.NormEps);
        using Tensor input = norm.IntoShape(new TensorShape(1, tokens, hidden));
        using Tensor output = _moe?.Forward(_backend, input, tokens) ?? new Tensor(input.Shape, DType.F32);
        if (_moe is null)
            DenseGluFfn.Apply(_backend, input, _gate!, _up!, _down!, output, _config.Intermediate, ActivationKind.Silu, 0, 0);
        using Tensor flat = output.IntoShape(stream.Shape);
        _backend.Add(stream, residual, flat);
        cancel.ThrowIfCancellationRequested();
    }

    public void Dispose()
    {
        _attention?.Dispose();
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _owned.Clear();
    }

    // Every shared layer must receive a prior selection. It must never compute an independent window.
    private sealed class SharedSelection : IDsaKeySelector
    {
        public static readonly SharedSelection Instance = new();
        public int KeyWidth => 0;
        public void Append(ReadOnlySpan<float> x, int tokens, int startPos, Tensor keyStore) =>
            throw new InvalidOperationException("A shared GLM loop layer cannot append independent keys.");
        public DsaKeySelection Select(ReadOnlySpan<float> x, ReadOnlySpan<float> qLatent, ReadOnlySpan<int> positions, int length, Tensor keyStore) =>
            throw new InvalidOperationException("A shared GLM loop layer needs the previous selection.");
        public void Dispose() { }
    }
}
