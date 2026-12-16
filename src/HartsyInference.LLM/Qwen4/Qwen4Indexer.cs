using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// The sparse indexer of the Qwen4 reference (prefill, at transformers c7dbc44): <c>Qwen4MoeTextQSAIndexer</c> and
/// <c>select_compression_indices</c> with <c>include_tail=True</c>. Each query keeps the top <c>indexer_budget / compress</c>
/// complete groups of <c>compress</c> tokens (scored by the summed ReLU of its indexer heads against the group's mean key),
/// plus the tail tokens of its own incomplete group. Shared by the reference and the engine model.
/// </summary>
internal static class Qwen4Indexer
{
    /// <summary>Visibility of key <c>j</c> to query <c>t</c> on a full-attention layer (<c>[T, T]</c>; only <c>j &lt;= t</c> can be set).
    /// <paramref name="ip"/> is the layer's indexer prefix, e.g. <c>model.language_model.layers.3.self_attn.indexer.</c>.</summary>
    internal static bool[,] Visibility(Qwen4Config cfg, IReadOnlyDictionary<string, float[]> w, float[] h, int T, string ip, int[]? positions = null)
    {
        int d = cfg.HiddenSize;
        int Hi = cfg.IndexerHeads, Di = cfg.IndexerHeadDim, R = cfg.RotaryDim, G = cfg.IndexerCompressRatio;
        float[] qkW = w[ip + "index_qk_proj.weight"];   // [(Hi + 1) * Di, d]: Hi query heads, then one shared key head
        float[] qNorm = w[ip + "q_layernorm.weight"], kNorm = w[ip + "k_layernorm.weight"];
        int outDim = (Hi + 1) * Di;

        float[] q = new float[T * Hi * Di], k = new float[T * Di];
        float[] qk = new float[outDim];
        for (int t = 0; t < T; t++)
        {
            MatVecRows(qkW, outDim, d, h.AsSpan(t * d, d), qk);
            Array.Copy(qk, 0, q, t * Hi * Di, Hi * Di);
            Array.Copy(qk, Hi * Di, k, t * Di, Di);
        }
        RmsNormHeads(q, T * Hi, Di, qNorm, cfg.RmsNormEps);

        // Partial rotary with the main model's frequencies (text positions 0..T-1), rotate-half on the first R dims.
        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(cfg.RopeTheta, 2.0 * j / R));
        byte[] axes = Qwen4Rope.Axes(cfg.MropeSection, half);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = Qwen4Rope.Phase(positions, T, axes, t, j) * invFreq[j];
                float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
                for (int hh = 0; hh < Hi; hh++) RotatePair(q, (t * Hi + hh) * Di, j, half, cs, sn);
            }

        // Pooled keys: mean of the raw key over each complete group, k_layernorm, then rope at the group's first token.
        int groups = T / G;
        float[] keys = new float[groups * Di];
        for (int g = 0; g < groups; g++)
            for (int c = 0; c < Di; c++)
            {
                float s = 0;
                for (int o = 0; o < G; o++) s += k[(g * G + o) * Di + c];
                keys[g * Di + c] = s / G;
            }
        RmsNormHeads(keys, groups, Di, kNorm, cfg.RmsNormEps);
        for (int g = 0; g < groups; g++)
            for (int j = 0; j < half; j++)
            {
                float ang = Qwen4Rope.Phase(positions, T, axes, g * G, j) * invFreq[j];
                RotatePair(keys, g * Di, j, half, MathF.Cos(ang), MathF.Sin(ang));
            }

        // Selection per query: top budget/G complete groups by score, then the tail of the incomplete group.
        int budgetGroups = cfg.IndexerBudget / G;
        float scale = 1f / MathF.Sqrt(Di);
        bool[,] visible = new bool[T, T];
        for (int t = 0; t < T; t++)
        {
            int complete = (t + 1) / G;   // complete groups whose tokens all lie at or before t
            float[] score = new float[complete];
            for (int g = 0; g < complete; g++)
            {
                float s = 0;
                for (int hh = 0; hh < Hi; hh++)
                {
                    float dot = 0;
                    for (int c = 0; c < Di; c++) dot += q[(t * Hi + hh) * Di + c] * keys[g * Di + c];
                    s += MathF.Max(dot, 0f);
                }
                score[g] = s * scale;
            }
            foreach (int g in Enumerable.Range(0, complete).OrderByDescending(g => score[g]).Take(budgetGroups))
                for (int o = 0; o < G; o++) visible[t, g * G + o] = true;
            for (int j = 0; j < G - 1; j++)
            {
                int tok = complete * G + j;
                if (tok <= t) visible[t, tok] = true;
            }
        }
        return visible;
    }
}

/// <summary>
/// The indexer of one full-attention layer, fed one token at a time. It keeps the raw indexer key of every token and the pooled
/// key (mean over the group, <c>k_layernorm</c>, rope at the group's first token) of every complete group, so a query's selection
/// reads only cached rows. Each row is computed exactly as <see cref="Qwen4Indexer.Visibility"/> computes it for the full sequence.
/// </summary>
internal sealed class Qwen4IndexerCache
{
    private readonly int _d, _Hi, _Di, _G, _budgetGroups, _half;
    private readonly float _eps, _scale;
    private readonly float[] _qkW, _qNorm, _kNorm, _invFreq, _qk, _q;
    private readonly byte[] _axes;                  // the M-RoPE axis of each rotary pair; all temporal for a text checkpoint
    private readonly Qwen4Rows _rawKeys;   // [tokens, Di]: the raw key head, before norm and rope
    private readonly Qwen4Rows _pooled;    // [complete groups, Di]: normalized, roped pooled keys
    private readonly List<int> _pos = [];  // 3 axis positions per appended token (temporal, height, width); the text index on every axis without M-RoPE

    internal Qwen4IndexerCache(Qwen4Config cfg, IReadOnlyDictionary<string, float[]> w, string ip)
    {
        _d = cfg.HiddenSize;
        _Hi = cfg.IndexerHeads;
        _Di = cfg.IndexerHeadDim;
        _G = cfg.IndexerCompressRatio;
        _budgetGroups = cfg.IndexerBudget / _G;
        _eps = cfg.RmsNormEps;
        _scale = 1f / MathF.Sqrt(_Di);
        _qkW = w[ip + "index_qk_proj.weight"];   // [(Hi + 1) * Di, d]: Hi query heads, then one shared key head
        _qNorm = w[ip + "q_layernorm.weight"];
        _kNorm = w[ip + "k_layernorm.weight"];
        _half = cfg.RotaryDim / 2;
        _axes = Qwen4Rope.Axes(cfg.MropeSection, _half);
        _invFreq = new float[_half];
        for (int j = 0; j < _half; j++) _invFreq[j] = (float)(1.0 / Math.Pow(cfg.RopeTheta, 2.0 * j / cfg.RotaryDim));
        _qk = new float[(_Hi + 1) * _Di];
        _q = new float[_Hi * _Di];
        _rawKeys = new Qwen4Rows(_Di);
        _pooled = new Qwen4Rows(_Di);
    }

    /// <summary>Tokens appended so far; the next token is at this absolute position.</summary>
    internal int Length => _rawKeys.Count;

    /// <summary>Appends the next token's hidden row (<c>d</c> values) and writes its visibility over keys <c>0..Length</c>, inclusive of
    /// itself, into <paramref name="visible"/> (which must hold exactly <c>Length + 1</c> entries). <paramref name="pos"/> is the token's
    /// three M-RoPE axis positions (temporal, height, width), or empty for text positions: the absolute index on every axis.</summary>
    internal void Append(ReadOnlySpan<float> h, Span<bool> visible, ReadOnlySpan<int> pos = default)
    {
        int t = _rawKeys.Count;
        if (visible.Length != t + 1) throw new ArgumentException($"The visibility row needs {t + 1} entries, got {visible.Length}.", nameof(visible));
        if (pos.Length != 0 && pos.Length != 3) throw new ArgumentException("An M-RoPE position is three axis values.", nameof(pos));
        int outDim = (_Hi + 1) * _Di;
        MatVecRows(_qkW, outDim, _d, h, _qk);
        AddKey(_qk.AsSpan(_Hi * _Di, _Di), pos);

        // Query: per-head RMSNorm, then partial rotary at the token's position.
        Array.Copy(_qk, 0, _q, 0, _Hi * _Di);
        RmsNormHeads(_q, _Hi, _Di, _qNorm, _eps);
        int at = _pos.Count - 3;
        for (int j = 0; j < _half; j++)
        {
            float ang = _pos[at + _axes[j]] * _invFreq[j];
            float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
            for (int hh = 0; hh < _Hi; hh++) RotatePair(_q, hh * _Di, j, _half, cs, sn);
        }

        int complete = (t + 1) / _G;

        // Selection: top budget/G complete groups by score (stable, ties to the lower group), then the tail of the incomplete group.
        float[] score = new float[complete];
        for (int g = 0; g < complete; g++)
        {
            ReadOnlySpan<float> key = _pooled.Row(g);
            float s = 0;
            for (int hh = 0; hh < _Hi; hh++) s += MathF.Max(Dot(_q.AsSpan(hh * _Di, _Di), key), 0f);
            score[g] = s * _scale;
        }
        visible.Clear();
        foreach (int g in Enumerable.Range(0, complete).OrderByDescending(g => score[g]).Take(_budgetGroups))
            for (int o = 0; o < _G; o++) visible[g * _G + o] = true;
        for (int j = 0; j < _G - 1; j++)
        {
            int tok = complete * _G + j;
            if (tok <= t) visible[tok] = true;
        }
    }

    /// <summary>Appends the next token's hidden row without selecting for it: its key row only, the same values <see cref="Append"/> computes
    /// (each output of the projection is its own dot product), so a row taken here and one taken by <see cref="Append"/> are interchangeable.</summary>
    internal void AppendKeyOnly(ReadOnlySpan<float> h, ReadOnlySpan<int> pos = default)
    {
        if (pos.Length != 0 && pos.Length != 3) throw new ArgumentException("An M-RoPE position is three axis values.", nameof(pos));
        Span<float> key = _qk.AsSpan(_Hi * _Di, _Di);
        MatVecRows(_qkW.AsSpan(_Hi * _Di * _d, _Di * _d), _Di, _d, h, key);
        AddKey(key, pos);
    }

    /// <summary>Records the raw key and positions of the next token; a token that completes a group pools it (the mean of the raw keys,
    /// k_layernorm, rope at the group's first token).</summary>
    private void AddKey(ReadOnlySpan<float> rawKey, ReadOnlySpan<int> pos)
    {
        int t = _rawKeys.Count;
        _rawKeys.Add(rawKey);
        _pos.Add(pos.Length == 3 ? pos[0] : t);
        _pos.Add(pos.Length == 3 ? pos[1] : t);
        _pos.Add(pos.Length == 3 ? pos[2] : t);
        if ((t + 1) % _G == 0) AddPooledKey((t + 1) / _G - 1);
    }

    private void AddPooledKey(int g)
    {
        float[] key = new float[_Di];
        for (int c = 0; c < _Di; c++)
        {
            float s = 0;
            for (int o = 0; o < _G; o++) s += _rawKeys.Row(g * _G + o)[c];
            key[c] = s / _G;
        }
        RmsNormHeads(key, 1, _Di, _kNorm, _eps);
        int at = g * _G * 3;   // the group's first token's axis positions
        for (int j = 0; j < _half; j++)
        {
            float ang = _pos[at + _axes[j]] * _invFreq[j];
            RotatePair(key, 0, j, _half, MathF.Cos(ang), MathF.Sin(ang));
        }
        _pooled.Add(key);
    }
}
