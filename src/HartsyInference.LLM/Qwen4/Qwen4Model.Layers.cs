using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>Dense causal attention with the query gate and partial rotary (text positions), where the sparse indexer's selection
    /// is an additive mask of <c>-∞</c> on every key a query does not see (docs/ATTENTION_CONTRACT.md §4).</summary>
    private float[] AttentionLayer(float[] h, int T, int layer, int[]? positions = null)
    {
        IBackend be = _layerBackends[layer];
        string sa = Prefix + $"layers.{layer}.self_attn.";
        int Hq = _cfg.NumHeads, Hkv = _cfg.NumKvHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim, d = _d;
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

        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        byte[] axes = Qwen4Rope.Axes(_cfg.MropeSection, half);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = Qwen4Rope.Phase(positions, T, axes, t, j) * invFreq[j];
                float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
                for (int hh = 0; hh < Hq; hh++) RotatePair(q, (t * Hq + hh) * hd, j, half, cs, sn);
                for (int hh = 0; hh < Hkv; hh++) RotatePair(k, (t * Hkv + hh) * hd, j, half, cs, sn);
            }

        bool[,] visible = Qwen4Indexer.Visibility(_cfg, _w, h, T, Prefix + $"layers.{layer}.self_attn.indexer.", positions);
        float[] bias = new float[T * T];
        for (int t = 0; t < T; t++)
            for (int j = 0; j < T; j++)
                bias[t * T + j] = visible[t, j] ? 0f : float.NegativeInfinity;

        float[] qHead = ToHeadMajor(q, T, Hq, hd), kHead = ToHeadMajor(k, T, Hkv, hd), vHead = ToHeadMajor(vFlat, T, Hkv, hd);
        using Tensor qT = HostMath.Tensor(qHead, 1, Hq, T, hd);
        using Tensor kT = HostMath.Tensor(kHead, 1, Hkv, T, hd);
        using Tensor vT = HostMath.Tensor(vHead, 1, Hkv, T, hd);
        using Tensor maskT = HostMath.Tensor(bias, 1, 1, T, T);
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

    /// <summary>Gated DeltaNet: projections, the causal conv and SiLU and the L2 norms (backend conv op), the delta-rule scan with the
    /// sigmoid output gate (backend op), then the output projection.</summary>
    private float[] DeltaNetLayer(float[] h, int T, int layer)
    {
        IBackend be = _layerBackends[layer];
        string la = Prefix + $"layers.{layer}.linear_attn.";
        int Hk = _cfg.LinearNumKeyHeads, Hv = _cfg.LinearNumValueHeads, dk = _cfg.LinearKeyHeadDim, dv = _cfg.LinearValueHeadDim;
        int keyDim = Hk * dk, valueDim = Hv * dv, convDim = ConvDim(), K = _cfg.LinearConvKernel, d = _d;

        // The query/key rows are grouped as stored; the value rows (and the z, beta and alpha rows) are in the converter's tiled head
        // order for a GGUF checkpoint, so they are permuted to grouped order here, before the conv and the delta scan read them.
        float[] qk = Lin(be, h, T, d, 2 * keyDim, la + "in_proj_qk.weight");
        float[] v = Lin(be, h, T, d, valueDim, la + "in_proj_v.weight");
        float[] z = Lin(be, h, T, d, valueDim, la + "in_proj_z.weight");
        float[] alphaRaw = Lin(be, h, T, d, Hv, la + "in_proj_a.weight");
        float[] betaRaw = Lin(be, h, T, d, Hv, la + "in_proj_b.weight");
        if (_valueOrder is not null)
        {
            v = GroupValues(v, T, Hv, dv);
            z = GroupValues(z, T, Hv, dv);
            alphaRaw = GroupValues(alphaRaw, T, Hv, 1);
            betaRaw = GroupValues(betaRaw, T, Hv, 1);
        }
        float[] qkvMixed = new float[T * convDim];
        for (int t = 0; t < T; t++)
        {
            Array.Copy(qk, t * 2 * keyDim, qkvMixed, t * convDim, 2 * keyDim);
            Array.Copy(v, t * valueDim, qkvMixed, t * convDim + 2 * keyDim, valueDim);
        }

        using Tensor mixedT = HostMath.Tensor(qkvMixed, T, convDim);
        using Tensor history = HostMath.Tensor(new float[(K - 1) * convDim], K - 1, convDim);
        using Tensor qT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor kT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor vT = new(new TensorShape(T, valueDim), DType.F32);
        be.SsmConvSplitPrefill(qT, kT, vT, mixedT, history, _tensors[la + "conv1d.weight"], K, Hk, dk, Hv, dv, 1e-6f,
            1f / MathF.Sqrt(dk));

        using Tensor zT = HostMath.Tensor(z, T, valueDim);
        using Tensor alphaT = HostMath.Tensor(alphaRaw, T, Hv);
        using Tensor betaT = HostMath.Tensor(betaRaw, T, Hv);
        using Tensor state = HostMath.Tensor(new float[Hv * dv * dk], Hv, dv, dk);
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
        // ssm_out's input columns are in the tiled order: the grouped scan output is tiled back to match the stored columns.
        float[] scan = outT.AsReadOnlySpan<float>().ToArray();
        if (_valueOrder is not null) scan = TileValues(scan, T, Hv, dv);
        return Lin(be, scan, T, valueDim, d, la + "out_proj.weight");
    }

    /// <summary>Tiled value rows to grouped: output head <c>g</c> reads tiled head <c>_valueOrder[g]</c>. <paramref name="hd"/> values per head.</summary>
    private float[] GroupValues(float[] x, int T, int Hv, int hd)
    {
        float[] o = new float[x.Length];
        for (int t = 0; t < T; t++)
            for (int g = 0; g < Hv; g++)
                Array.Copy(x, t * Hv * hd + _valueOrder![g] * hd, o, t * Hv * hd + g * hd, hd);
        return o;
    }

    /// <summary>Grouped value heads back to the tiled order the stored <c>ssm_out</c> columns expect (the inverse of <see cref="GroupValues"/>).</summary>
    private float[] TileValues(float[] x, int T, int Hv, int hd)
    {
        float[] o = new float[x.Length];
        for (int t = 0; t < T; t++)
            for (int g = 0; g < Hv; g++)
                Array.Copy(x, t * Hv * hd + g * hd, o, t * Hv * hd + _valueOrder![g] * hd, hd);
        return o;
    }

    /// <summary>Sparse MoE: a softmax router with top-k and renormalized weights, routed SwiGLU experts (gate rows first in the fused
    /// <c>gate_up_proj</c>), and the shared expert scaled by its sigmoid gate.</summary>
    private float[] MoeLayer(float[] h, int T, int layer)
    {
        IBackend be = _layerBackends[layer];
        string mp = Prefix + $"layers.{layer}.mlp.";
        int E = _cfg.NumExperts, K = _cfg.NumExpertsPerTok, I = _cfg.MoeIntermediateSize, Is = _cfg.SharedExpertIntermediateSize, d = _d;
        float[] logits = Lin(be, h, T, d, E, mp + "gate.weight");
        using Tensor logitsT = HostMath.Tensor(logits, T, E);
        using Tensor probsT = new(new TensorShape(T, E), DType.F32);
        be.SoftmaxRows(probsT, logitsT, T, E);
        float[] probs = probsT.AsReadOnlySpan<float>().ToArray();

        // Route: per token the K largest probabilities (ties to the lower expert index), renormalized.
        List<int>[] tokensOf = new List<int>[E];
        List<float>[] weightOf = new List<float>[E];
        for (int e = 0; e < E; e++) { tokensOf[e] = []; weightOf[e] = []; }
        for (int t = 0; t < T; t++)
        {
            int[] order = new int[K];
            bool[] taken = new bool[E];
            for (int k = 0; k < K; k++)
            {
                int best = -1;
                for (int e = 0; e < E; e++)
                    if (!taken[e] && (best < 0 || probs[t * E + e] > probs[t * E + best])) best = e;
                taken[best] = true;
                order[k] = best;
            }
            float topSum = 0;
            foreach (int e in order) topSum += probs[t * E + e];
            foreach (int e in order)
            {
                tokensOf[e].Add(t);
                weightOf[e].Add(probs[t * E + e] / topSum);
            }
        }

        float[] outp = new float[T * d];
        EnsureExpertGroupsResident(be, layer);
        for (int e = 0; e < E; e++)
        {
            int n = tokensOf[e].Count;
            if (n == 0) continue;
            float[] x = new float[n * d];
            for (int r = 0; r < n; r++) Array.Copy(h, tokensOf[e][r] * d, x, r * d, d);
            float[] gate = Lin(be, x, n, d, I, mp + $"experts.{e}.gate_proj.weight");
            float[] up = Lin(be, x, n, d, I, mp + $"experts.{e}.up_proj.weight");
            float[] act = SiluTimes(be, gate, up, n * I, I);
            float[] expOut = Lin(be, act, n, I, d, mp + $"experts.{e}.down_proj.weight");
            // A single-device trunk cannot hold every expert, so each expert's device copies are released after use. A split placement
            // keeps its layers' experts resident: the split is what makes them fit.
            if (_releaseExperts) be.FreeWeights([_m[mp + $"experts.{e}.gate_proj.weight"], _m[mp + $"experts.{e}.up_proj.weight"], _m[mp + $"experts.{e}.down_proj.weight"]]);
            for (int r = 0; r < n; r++)
            {
                int t = tokensOf[e][r];
                float weight = weightOf[e][r];
                for (int c = 0; c < d; c++) outp[t * d + c] += weight * expOut[r * d + c];
            }
        }

        if (Is > 0)
        {
            float[] sg = Lin(be, h, T, d, Is, mp + "shared_expert.gate_proj.weight");
            float[] su = Lin(be, h, T, d, Is, mp + "shared_expert.up_proj.weight");
            float[] sAct = SiluTimes(be, sg, su, T * Is, Is);
            float[] sOut = Lin(be, sAct, T, Is, d, mp + "shared_expert.down_proj.weight");
            float[] dots = Lin(be, h, T, d, 1, mp + "shared_expert_gate.weight");
            using Tensor dotT = HostMath.Tensor(dots, T, 1);
            using Tensor gateT = new(new TensorShape(T, 1), DType.F32);
            be.Sigmoid(gateT, dotT);
            float[] gateScalar = gateT.AsReadOnlySpan<float>().ToArray();
            for (int t = 0; t < T; t++)
                for (int c = 0; c < d; c++) outp[t * d + c] += gateScalar[t] * sOut[t * d + c];
        }
        return outp;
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
    private static float[] ToHeadMajor(float[] x, int T, int H, int hd)
    {
        float[] y = new float[x.Length];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < H; hh++)
                Array.Copy(x, (t * H + hh) * hd, y, (hh * T + t) * hd, hd);
        return y;
    }

    /// <summary><c>silu(gate) * up</c> over <paramref name="count"/> values, the SiLU through the backend.</summary>
    private float[] SiluTimes(IBackend be, float[] gate, float[] up, int count, int width)
    {
        using Tensor gateT = HostMath.Tensor(gate, count / width, width);
        using Tensor siluT = new(new TensorShape(count / width, width), DType.F32);
        be.Silu(siluT, gateT);
        float[] s = siluT.AsReadOnlySpan<float>().ToArray();
        for (int i = 0; i < count; i++) s[i] *= up[i];
        return s;
    }
}
