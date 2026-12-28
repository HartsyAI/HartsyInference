using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;

namespace HartsyInference.LLM.Ling33Flash;

/// <summary>Scores complete blocks after gated pooling, normalization and leading RoPE.
/// The causal tail is always visible and does not count against the block budget.</summary>
internal sealed class Ling33FlashSelector : IDsaKeySelector
{
    private readonly IBackend _backend;
    private readonly DsaAttentionSettings _s;
    private readonly IRopeRowSource _rope;
    private readonly int _width, _heads, _ratio, _budget;
    private readonly float _eps;
    private readonly Tensor _wq, _wk, _weights, _gate, _ape, _norm, _bias;

    /// <summary>Borrows the layer's weight views and uses its plain rotary table.</summary>
    internal Ling33FlashSelector(IBackend backend, DsaAttentionSettings settings, IRopeRowSource rope,
        HfConfigFields text, Func<string, TensorShape, Tensor> read)
    {
        _backend = backend;
        _s = settings;
        _rope = rope;
        _width = text.Int("index_head_dim");
        _heads = text.Int("index_n_heads");
        _ratio = text.Int("index_compress_ratio");
        int topK = text.Int("index_topk");
        _eps = (float)text.Double("index_k_norm_eps");
        if (_width < settings.QkRopeDim || _heads < 1 || _ratio < 1 || topK < _ratio || topK % _ratio != 0
            || !float.IsFinite(_eps) || _eps <= 0)
            throw new InvalidDataException("Invalid Ling compressed indexer dimensions or budget.");
        _budget = topK / _ratio;
        _wq = read("indexer.wq_b.weight", new(checked(_heads * _width), _s.QLoraRank));
        _wk = read("indexer.wk.weight", new(_width, _s.Dim));
        _weights = read("indexer.weights_proj.weight", new(_heads, _s.Dim));
        _gate = read("indexer.wk_gate.weight", new(_width, _s.Dim));
        _ape = read("indexer.wk_gate_ape", new(_ratio, _width));
        _norm = read("indexer.k_norm.weight", new(_width));
        _bias = read("indexer.k_norm.bias", new(_width));
    }

    /// <inheritdoc/>
    public int KeyWidth => checked(2 * _width);

    /// <inheritdoc/>
    public void Append(ReadOnlySpan<float> x, int tokens, int startPos, Tensor keyStore)
    {
        if (keyStore.Shape.Rank != 2 || keyStore.Shape[1] != KeyWidth || keyStore.Shape[0] < startPos + tokens)
            throw new ArgumentException("Expected space for one raw key and gate per position.", nameof(keyStore));
        float[] raw = HostOps.Project(_backend, x, tokens, _s.Dim, _wk, _width, preserveF32Input: true);
        float[] gate = HostOps.Project(_backend, x, tokens, _s.Dim, _gate, _width, preserveF32Input: true);
        Span<float> cache = keyStore.AsSpan<float>();
        for (int i = 0; i < tokens; i++)
        {
            int offset = (startPos + i) * KeyWidth;
            raw.AsSpan(i * _width, _width).CopyTo(cache[offset..]);
            gate.AsSpan(i * _width, _width).CopyTo(cache[(offset + _width)..]);
        }
    }

    /// <inheritdoc/>
    public DsaKeySelection Select(ReadOnlySpan<float> x, ReadOnlySpan<float> qLatent, ReadOnlySpan<int> positions,
        int length, Tensor keyStore)
    {
        int pools = length / _ratio;
        int[] picks = pools <= _budget ? [] : RankBlocks(x, qLatent, positions, keyStore, pools);
        List<int>[] rows = new List<int>[positions.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            int visible = positions[i] + 1;
            int complete = visible / _ratio;
            if (complete <= _budget)
            {
                rows[i] = [.. Enumerable.Range(0, visible)];
                continue;
            }
            List<int> row = new(_ratio * _budget + visible % _ratio);
            foreach (int block in picks.AsSpan(i * _budget, _budget))
                for (int j = 0; j < _ratio; j++) row.Add(block * _ratio + j);
            for (int tail = complete * _ratio; tail < visible; tail++) row.Add(tail);
            rows[i] = row;
        }
        return DsaCompressedPool.Pack(rows);
    }

    private int[] RankBlocks(ReadOnlySpan<float> x, ReadOnlySpan<float> qLatent, ReadOnlySpan<int> positions,
        Tensor cache, int pools)
    {
        int tokens = positions.Length;
        ReadOnlySpan<float> store = cache.AsReadOnlySpan<float>();
        float[] pooled = new float[pools * _width];
        DsaCompressedPool.GatedSoftmaxPool(store, store[_width..], KeyWidth, _ape.AsReadOnlySpan<float>(),
            pools, _ratio, _width, pooled);
        HostOps.LayerNorm(_backend, pooled, _width, _norm, _bias, _eps);
        int[] anchors = [.. Enumerable.Range(0, pools).Select(i => i * _ratio)];
        PartialRotary.RotateLeading(_backend, _rope, _s.QkRopeDim, pooled, [1, pools, _width], anchors,
            false, RotaryPairing.Interleaved);
        float[] queries = HostOps.Project(_backend, qLatent, tokens, _s.QLoraRank, _wq, _heads * _width, preserveF32Input: true);
        PartialRotary.RotateLeading(_backend, _rope, _s.QkRopeDim, queries, [1, tokens, _heads, _width], positions.ToArray(),
            false, RotaryPairing.Interleaved);
        float[] weights = HostOps.Project(_backend, x, tokens, _s.Dim, _weights, _heads, preserveF32Input: true);
        using Tensor limits = new(new TensorShape(tokens), DType.I32);
        for (int i = 0; i < tokens; i++) limits.AsSpan<int>()[i] = (positions[i] + 1) / _ratio;
        using Tensor keys = HostMath.Tensor(pooled, pools, _width);
        using Tensor q = HostMath.Tensor(queries, tokens, _heads, _width);
        using Tensor w = HostMath.Tensor(weights, tokens, _heads);
        using Tensor scores = new(new TensorShape(tokens, pools), DType.F32);
        _backend.IndexerScores(scores, q, new LatentSource(LatentEncoding.F32, keys, null, pools, _width), w, limits, null, 1f);
        using Tensor picks = new(new TensorShape(tokens, _budget), DType.I32);
        _backend.SparseTopK(picks, scores, limits, _budget, 0);
        return picks.AsReadOnlySpan<int>().ToArray();
    }

    /// <inheritdoc/>
    public void Dispose() { }
}
