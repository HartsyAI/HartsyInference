using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>Dense causal attention with the query gate and partial rotary, where the sparse indexer's selection is an additive mask of
    /// <c>-∞</c> on every key a query does not see (docs/ATTENTION_CONTRACT.md §4). The <paramref name="T"/> rows are the new positions;
    /// the keys and values of the earlier positions come from the layer's cache, and the new ones are appended to it.
    /// <paramref name="positions"/> is the new rows' axis-major M-RoPE positions (<c>[3 · T]</c>), or null for text positions. Takes ownership of
    /// <paramref name="h"/> (<c>[T, d]</c>) and returns the output <c>[T, d]</c>; <paramref name="h"/> is read on the host once, for the indexer.</summary>
    private Tensor AttentionLayer(Tensor h, int T, int layer, Qwen4DecodeState st, int[]? positions = null)
    {
        IBackend be = _layerBackends[layer];
        string sa = Prefix + $"layers.{layer}.self_attn.";
        int Hq = _cfg.NumHeads, Hkv = _cfg.NumKvHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim, d = _d;
        Qwen4LayerState ls = st.Layers[layer];
        Qwen4Rows keys = ls.Keys!, values = ls.Values!;
        Qwen4IndexerCache indexer = ls.Indexer!;
        int P = keys.Count, total = P + T;

        // q, k and v stay on the backend through the norms and the rotation; only the new k and v rows are read, for the host caches.
        using Tensor xT = h;
        using Tensor qgRows = Project(be, xT, T, Hq * 2 * hd, sa + "q_proj.weight").IntoShape(new TensorShape(T * Hq, 2 * hd));   // per head: query, then gate
        using Tensor qRows = new(new TensorShape(T * Hq, hd), DType.F32);
        using Tensor gateRows = new(new TensorShape(T * Hq, hd), DType.F32);
        be.SliceLastDim(qRows, qgRows, 0);
        be.SliceLastDim(gateRows, qgRows, hd);
        using Tensor kRows = Project(be, xT, T, Hkv * hd, sa + "k_proj.weight").IntoShape(new TensorShape(1, T, Hkv, hd));
        using Tensor vT = Project(be, xT, T, Hkv * hd, sa + "v_proj.weight");

        using Tensor qNorm = new(new TensorShape(T * Hq, hd), DType.F32);
        using Tensor kNorm = new(new TensorShape(1, T, Hkv, hd), DType.F32);
        be.RmsNorm(qNorm, qRows, _tensors[sa + "q_norm.weight"], _cfg.RmsNormEps);
        be.RmsNorm(kNorm, kRows, _tensors[sa + "k_norm.weight"], _cfg.RmsNormEps);

        // Rotary at the absolute positions P..P+T-1 (or the M-RoPE phases): the same cos/sin the host loop used, as [T, hd] tables.
        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        byte[] axes = Qwen4Rope.Axes(_cfg.MropeSection, half);
        float[] cosTable = new float[T * hd], sinTable = new float[T * hd];
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = (positions is null ? P + t : Qwen4Rope.Phase(positions, T, axes, t, j)) * invFreq[j];
                cosTable[t * hd + j] = cosTable[t * hd + j + half] = MathF.Cos(ang);
                sinTable[t * hd + j] = sinTable[t * hd + j + half] = MathF.Sin(ang);
            }
        using Tensor qRot = qNorm.IntoShape(new TensorShape(1, T, Hq, hd));
        using Tensor cosT = HostMath.Tensor(cosTable, 1, T, hd);
        using Tensor sinT = HostMath.Tensor(sinTable, 1, T, hd);
        be.Rotary(RotaryCall.TokenMajor(qRot, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, R));
        be.Rotary(RotaryCall.TokenMajor(kNorm, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, R));
        keys.AddRows(kNorm.AsReadOnlySpan<float>());
        values.AddRows(vT.AsReadOnlySpan<float>());

        // The last use of h: reading it gives up its device copy.
        ReadOnlySpan<float> hHost = xT.AsReadOnlySpan<float>();
        // The additive mask: query t (absolute P + t) sees the keys the indexer selects among 0..P+t, and no later key.
        float[] bias = new float[T * total];
        bool[] visible = new bool[total];
        for (int t = 0; t < T; t++)
        {
            int[]? pos = positions is null ? null : [positions[t], positions[T + t], positions[2 * T + t]];
            indexer.Append(hHost.Slice(t * d, d), visible.AsSpan(0, P + t + 1), pos);
            for (int j = 0; j < total; j++) bias[t * total + j] = j <= P + t && visible[j] ? 0f : float.NegativeInfinity;
        }

        // The history is uploaded token-major and reordered head-major on the backend.
        using Tensor qT = new(new TensorShape(1, Hq, T, hd), DType.F32);
        be.Permute0213(qT, qRot, T, Hq, hd);
        using Tensor kHead = new(new TensorShape(1, Hkv, total, hd), DType.F32);
        using Tensor vHead = new(new TensorShape(1, Hkv, total, hd), DType.F32);
        using (Tensor kHist = HostMath.Tensor(keys.Data(total), total, Hkv, hd)) be.Permute0213(kHead, kHist, total, Hkv, hd);
        using (Tensor vHist = HostMath.Tensor(values.Data(total), total, Hkv, hd)) be.Permute0213(vHead, vHist, total, Hkv, hd);
        using Tensor maskT = HostMath.Tensor(bias, 1, 1, T, total);
        using Tensor ctxHead = new(new TensorShape(1, Hq, T, hd), DType.F32);
        be.ScaledDotProductAttention(ctxHead, qT, kHead, vHead, maskT, 1f / MathF.Sqrt(hd));

        // Token-major context, times sigmoid(gate), then the output projection.
        using Tensor ctxTok = new(new TensorShape(T, Hq * hd), DType.F32);
        be.Permute0213(ctxTok, ctxHead, Hq, T, hd);
        using Tensor gateSig = new(new TensorShape(T, Hq * hd), DType.F32);
        using Tensor gateFlat = gateRows.IntoShape(new TensorShape(T, Hq * hd));
        be.Sigmoid(gateSig, gateFlat);
        using Tensor gated = new(new TensorShape(T, Hq * hd), DType.F32);
        be.Mul(gated, ctxTok, gateSig);
        return Project(be, gated, T, d, sa + "o_proj.weight");
    }

    /// <summary>Gated DeltaNet over the <paramref name="T"/> new rows: projections, the causal conv and SiLU and the L2 norms (backend conv op),
    /// the delta-rule scan with the sigmoid output gate (backend op), then the output projection. The conv history and the recurrent state
    /// are the layer's carried tensors, advanced in place, so a call continues the sequence. Takes ownership of <paramref name="h"/>
    /// (<c>[T, d]</c>) and returns the output <c>[T, d]</c>; nothing is read on the host.</summary>
    private Tensor DeltaNetLayer(Tensor h, int T, int layer, Qwen4DecodeState st)
    {
        IBackend be = _layerBackends[layer];
        string la = Prefix + $"layers.{layer}.linear_attn.";
        int Hk = _cfg.LinearNumKeyHeads, Hv = _cfg.LinearNumValueHeads, dk = _cfg.LinearKeyHeadDim, dv = _cfg.LinearValueHeadDim;
        int keyDim = Hk * dk, valueDim = Hv * dv, convDim = ConvDim(), K = _cfg.LinearConvKernel, d = _d;
        Tensor history = st.Layers[layer].ConvHistory!, state = st.Layers[layer].Recurrent!;

        using Tensor xT = h;
        using Tensor qkRaw = Project(be, xT, T, 2 * keyDim, la + "in_proj_qk.weight");
        using Tensor vRaw = Project(be, xT, T, valueDim, la + "in_proj_v.weight");
        using Tensor zT = Project(be, xT, T, valueDim, la + "in_proj_z.weight");
        using Tensor alphaT = Project(be, xT, T, Hv, la + "in_proj_a.weight");
        using Tensor betaT = Project(be, xT, T, Hv, la + "in_proj_b.weight");
        using Tensor mixedT = new(new TensorShape(T, convDim), DType.F32);
        be.Concat(mixedT, [qkRaw, vRaw], 1);

        using Tensor qT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor kT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor vT = new(new TensorShape(T, valueDim), DType.F32);
        be.SsmConvSplitPrefill(qT, kT, vT, mixedT, history, _tensors[la + "conv1d.weight"], K, Hk, dk, Hv, dv, 1e-6f,
            1f / MathF.Sqrt(dk));

        using Tensor outT = new(new TensorShape(T, valueDim), DType.F32);
        if (_cfg.OutputGateSilu)
        {
            be.SsmDeltaPrefill(outT, state, qT, kT, vT, zT, alphaT, betaT, _tensors[la + "dt_bias"], _tensors[la + "neg_exp_A"],
                _tensors[la + "norm.weight"], Hv, dv, dk, Hv / Hk, _cfg.RmsNormEps);
        }
        else
        {
            be.SsmDeltaPrefillSigmoidGate(outT, state, qT, kT, vT, zT, alphaT, betaT, _tensors[la + "dt_bias"],
                _tensors[la + "neg_exp_A"], _tensors[la + "norm.weight"], Hv, dv, dk, Hv / Hk, _cfg.RmsNormEps);
        }
        return Project(be, outT, T, d, la + "out_proj.weight");
    }

    /// <summary>A projection <c>y = x Wᵀ</c> on <paramref name="be"/> from a tensor to a new tensor <c>[rows, outDim]</c>; no host copy.</summary>
    private Tensor Project(IBackend be, Tensor x, int rows, int outDim, string key)
    {
        Tensor y = new(new TensorShape(rows, outDim), DType.F32);
        be.Linear(y, x, _m[key], null);
        return y;
    }

    /// <summary>Sparse MoE through the layer's <see cref="MoeFeedForward"/>: softmax router with top-k and renormalized weights, gated
    /// SwiGLU experts, and the shared expert scaled by its sigmoid gate. When a <see cref="MoeExpertOffload"/> is attached to the layer
    /// the routed experts it does not hold run on the host or stream to the device; otherwise they run resident. Takes ownership of
    /// <paramref name="h"/> (<c>[T, d]</c>) and returns the output <c>[T, d]</c>.</summary>
    private Tensor MoeLayer(Tensor h, int T, int layer)
    {
        using Tensor x = h.IntoShape(new TensorShape(1, T, _d));
        return _moe[layer]!.Forward(_layerBackends[layer], x, T).IntoShape(new TensorShape(T, _d));
    }
}
