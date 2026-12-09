using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>Dense causal attention with the query gate and partial rotary, where the sparse indexer's selection is an additive mask of
    /// <c>-∞</c> on every key a query does not see (docs/ATTENTION_CONTRACT.md §4). The <paramref name="T"/> rows are the new positions;
    /// the keys and values of the earlier positions come from the layer's cache, and the new ones are appended to it.
    /// <paramref name="positions"/> is the new rows' axis-major M-RoPE positions (<c>[3 · T]</c>), or null for text positions.</summary>
    private float[] AttentionLayer(float[] h, int T, int layer, Qwen4DecodeState st, int[]? positions = null)
    {
        IBackend be = _layerBackends[layer];
        string sa = Prefix + $"layers.{layer}.self_attn.";
        int Hq = _cfg.NumHeads, Hkv = _cfg.NumKvHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim, d = _d;
        Qwen4LayerState ls = st.Layers[layer];
        Qwen4Rows keys = ls.Keys!, values = ls.Values!;
        Qwen4IndexerCache indexer = ls.Indexer!;
        int P = keys.Count, total = P + T;

        float[] qFull = Lin(be, h, T, d, Hq * 2 * hd, sa + "q_proj.weight");   // per head: query block, then gate block
        float[] kFlat = Lin(be, h, T, d, Hkv * hd, sa + "k_proj.weight");
        float[] vFlat = Lin(be, h, T, d, Hkv * hd, sa + "v_proj.weight");

        float[] q = new float[T * Hq * hd], gate = new float[T * Hq * hd];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < Hq; hh++)
            {
                int src = t * Hq * 2 * hd + hh * 2 * hd;
                Array.Copy(qFull, src, q, (t * Hq + hh) * hd, hd);
                Array.Copy(qFull, src + hd, gate, (t * Hq + hh) * hd, hd);
            }
        float[] k = kFlat;
        q = RmsNormRows(be, q, T * Hq, hd, sa + "q_norm.weight");
        k = RmsNormRows(be, k, T * Hkv, hd, sa + "k_norm.weight");

        // Rotary at the absolute positions P..P+T-1.
        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        byte[] axes = Qwen4Rope.Axes(_cfg.MropeSection, half);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = (positions is null ? P + t : Qwen4Rope.Phase(positions, T, axes, t, j)) * invFreq[j];
                float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
                for (int hh = 0; hh < Hq; hh++) RotatePair(q, (t * Hq + hh) * hd, j, half, cs, sn);
                for (int hh = 0; hh < Hkv; hh++) RotatePair(k, (t * Hkv + hh) * hd, j, half, cs, sn);
            }
        keys.AddRows(k);
        values.AddRows(vFlat);

        // The additive mask: query t (absolute P + t) sees the keys the indexer selects among 0..P+t, and no later key.
        float[] bias = new float[T * total];
        bool[] visible = new bool[total];
        for (int t = 0; t < T; t++)
        {
            int[]? pos = positions is null ? null : [positions[t], positions[T + t], positions[2 * T + t]];
            indexer.Append(h.AsSpan(t * d, d), visible.AsSpan(0, P + t + 1), pos);
            for (int j = 0; j < total; j++) bias[t * total + j] = j <= P + t && visible[j] ? 0f : float.NegativeInfinity;
        }

        float[] qHead = ToHeadMajor(q, T, Hq, hd), kHead = ToHeadMajor(keys.Data(total), total, Hkv, hd), vHead = ToHeadMajor(values.Data(total), total, Hkv, hd);
        using Tensor qT = HostMath.Tensor(qHead, 1, Hq, T, hd);
        using Tensor kT = HostMath.Tensor(kHead, 1, Hkv, total, hd);
        using Tensor vT = HostMath.Tensor(vHead, 1, Hkv, total, hd);
        using Tensor maskT = HostMath.Tensor(bias, 1, 1, T, total);
        using Tensor ctxT = new(new TensorShape(1, Hq, T, hd), DType.F32);
        be.ScaledDotProductAttention(ctxT, qT, kT, vT, maskT, 1f / MathF.Sqrt(hd));
        float[] ctxHead = ctxT.AsReadOnlySpan<float>().ToArray();

        // Token-major context, times sigmoid(gate), then the output projection.
        using Tensor gateT = HostMath.Tensor(gate, T * Hq * hd);
        using Tensor gateS = new(new TensorShape(T * Hq * hd), DType.F32);
        be.Sigmoid(gateS, gateT);
        float[] gateSig = gateS.AsReadOnlySpan<float>().ToArray();
        float[] ctx = new float[T * Hq * hd];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < Hq; hh++)
                for (int c = 0; c < hd; c++)
                {
                    int dst = (t * Hq + hh) * hd + c;
                    ctx[dst] = ctxHead[(hh * T + t) * hd + c] * gateSig[dst];
                }
        return Lin(be, ctx, T, Hq * hd, d, sa + "o_proj.weight");
    }

    /// <summary>Gated DeltaNet over the <paramref name="T"/> new rows: projections, the causal conv and SiLU and the L2 norms (backend conv op),
    /// the delta-rule scan with the sigmoid output gate (backend op), then the output projection. The conv history and the recurrent state
    /// are the layer's carried tensors, advanced in place, so a call continues the sequence.</summary>
    private float[] DeltaNetLayer(float[] h, int T, int layer, Qwen4DecodeState st)
    {
        IBackend be = _layerBackends[layer];
        string la = Prefix + $"layers.{layer}.linear_attn.";
        int Hk = _cfg.LinearNumKeyHeads, Hv = _cfg.LinearNumValueHeads, dk = _cfg.LinearKeyHeadDim, dv = _cfg.LinearValueHeadDim;
        int keyDim = Hk * dk, valueDim = Hv * dv, convDim = ConvDim(), K = _cfg.LinearConvKernel, d = _d;
        Tensor history = st.Layers[layer].ConvHistory!, state = st.Layers[layer].Recurrent!;

        // Every tensor stays on the backend from the input to the scan output; only the layer's result is read on the host.
        using Tensor xT = HostMath.Tensor(h, T, d);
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
        using Tensor yT = Project(be, outT, T, d, la + "out_proj.weight");
        return yT.AsReadOnlySpan<float>().ToArray();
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
    /// the routed experts it does not hold run on the host or stream to the device; otherwise they run resident.</summary>
    private float[] MoeLayer(float[] h, int T, int layer)
    {
        using Tensor x = HostMath.Tensor(h, 1, T, _d);
        using Tensor y = _moe[layer]!.Forward(_layerBackends[layer], x, T);
        return y.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Per-head RMSNorm through <see cref="HartsyInference.Core.Backends.IBackend.RmsNorm"/> with the folded <c>1 + w</c> weight.</summary>
    private float[] RmsNormRows(IBackend be, float[] x, int rows, int hd, string weightKey)
    {
        using Tensor input = HostMath.Tensor(x, rows, hd);
        using Tensor output = new(new TensorShape(rows, hd), DType.F32);
        be.RmsNorm(output, input, _tensors[weightKey], _cfg.RmsNormEps);
        return output.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Token-major <c>[T, H, hd]</c> to head-major <c>[H, T, hd]</c>.</summary>
    private static float[] ToHeadMajor(ReadOnlySpan<float> x, int T, int H, int hd)
    {
        float[] y = new float[x.Length];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < H; hh++)
                x.Slice((t * H + hh) * hd, hd).CopyTo(y.AsSpan((hh * T + t) * hd, hd));
        return y;
    }

}
