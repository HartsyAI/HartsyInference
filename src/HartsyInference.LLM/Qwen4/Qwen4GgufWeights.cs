using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads a <c>qwen4exp</c> GGUF (llama.cpp's <c>conversion/qwen4exp.py</c> layout, F32) into the HF-named tensors the Qwen4 trunk reads.
/// It undoes the converter's transforms: merged matrices are split back, V heads go from tiled to grouped order, and the <c>1+w</c> norms return to <c>w</c>.
/// The config comes from the checkpoint's <c>config.json</c>; the GGUF metadata is not read yet.</summary>
internal static class Qwen4GgufWeights
{
    private const string Prefix = "model.language_model.";

    /// <exception cref="InvalidDataException">A tensor is missing or not F32, or the layout does not match <paramref name="cfg"/>.</exception>
    internal static Qwen4Weights Load(string ggufPath, Qwen4Config cfg)
    {
        ArgumentException.ThrowIfNullOrEmpty(ggufPath);
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(ggufPath);
        Dictionary<string, Tensor> t = GgufModelLoader.RelabelRank2ToPyTorchOrder(handle.Weights);
        Dictionary<string, float[]> w = new(StringComparer.Ordinal);
        List<IDisposable> owned = [];
        try
        {
            Convert(t, cfg, w);
            return Qwen4ReferenceModel.Finish(cfg, w, new Dictionary<string, SafeTensorFile>(StringComparer.Ordinal), owned);
        }
        catch
        {
            foreach (IDisposable d in owned) d.Dispose();
            throw;
        }
    }

    private static void Convert(Dictionary<string, Tensor> t, Qwen4Config cfg, Dictionary<string, float[]> w)
    {
        int n = cfg.HcCount, d = cfg.HiddenSize, r = cfg.HcLowRank, W = n * d;
        int K = cfg.LinearNumKeyHeads, Hv = cfg.LinearNumValueHeads, dk = cfg.LinearKeyHeadDim, dv = cfg.LinearValueHeadDim;
        int R = Hv / K;

        w[Prefix + "embed_tokens.weight"] = F(t, "token_embd.weight");
        w["lm_head.weight"] = F(t, "output.weight");
        w[Prefix + "hyper_connection_mixer.hc_norm.weight"] = MinusOne(F(t, "output_hc_norm.weight"));
        w[Prefix + "hyper_connection_mixer.input_mix_weight_down.weight"] = F(t, "output_hc_down.weight");
        w[Prefix + "hyper_connection_mixer.input_mix_weight_up.weight"] = F(t, "output_hc_up.weight");

        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.", b = $"blk.{i}.";
            foreach ((string hc, string tag) in new[] { ("attn_hyper_connection.", "attn"), ("mlp_hyper_connection.", "ffn") })
            {
                w[p + hc + "hc_norm.weight"] = MinusOne(F(t, b + $"hc_{tag}_norm.weight"));
                float[] downInject = F(t, b + $"hc_{tag}_down_inject.weight");
                w[p + hc + "input_mix_weight_down.weight"] = downInject[..(r * W)];
                w[p + hc + "block_inject_weight.weight"] = downInject[(r * W)..];
                w[p + hc + "input_mix_weight_up.weight"] = F(t, b + $"hc_{tag}_up.weight");
            }

            w[p + "mlp.gate.weight"] = F(t, b + "ffn_gate_inp.weight");
            w[p + "mlp.shared_expert_gate.weight"] = F(t, b + "ffn_gate_inp_shexp.weight");
            w[p + "mlp.shared_expert.gate_proj.weight"] = F(t, b + "ffn_gate_shexp.weight");
            w[p + "mlp.shared_expert.up_proj.weight"] = F(t, b + "ffn_up_shexp.weight");
            w[p + "mlp.shared_expert.down_proj.weight"] = F(t, b + "ffn_down_shexp.weight");
            Experts(t, b, p, cfg, w);

            if (cfg.IsLinear(i))
            {
                // attn_qkv_gate = [qk | v | z] rows; ssm_beta_alpha = [beta | alpha]; both value parts are tiled.
                float[] qkvGate = F(t, b + "attn_qkv_gate.weight");
                int qkRows = 2 * K * dk, vRows = Hv * dv;
                float[] qk = qkvGate[..(qkRows * d)], v = qkvGate[(qkRows * d)..((qkRows + vRows) * d)], z = qkvGate[((qkRows + vRows) * d)..];
                w[p + "linear_attn.in_proj_qkv.weight"] = Concat(qk, Untile(v, K, R, dv));
                w[p + "linear_attn.in_proj_z.weight"] = Untile(z, K, R, dv);
                float[] betaAlpha = F(t, b + "ssm_beta_alpha.weight");
                w[p + "linear_attn.in_proj_b.weight"] = Untile(betaAlpha[..(Hv * d)], K, R, 1);
                w[p + "linear_attn.in_proj_a.weight"] = Untile(betaAlpha[(Hv * d)..], K, R, 1);
                float[] conv = F(t, b + "ssm_conv1d.weight");
                int convQk = 2 * K * dk * cfg.LinearConvKernel;
                w[p + "linear_attn.conv1d.weight"] = Concat(conv[..convQk], Untile(conv[convQk..], K, R, dv));
                // ssm_a = -exp(A_log); the trunk takes A_log.
                w[p + "linear_attn.A_log"] = Untile(Log(Negate(F(t, b + "ssm_a"))), K, R, 1);
                w[p + "linear_attn.dt_bias"] = Untile(F(t, b + "ssm_dt.bias"), K, R, 1);
                w[p + "linear_attn.norm.weight"] = F(t, b + "ssm_norm.weight");
                // ssm_out is [D, Hv*dv]; its value-head columns are tiled, so untile the transpose's rows and transpose back.
                w[p + "linear_attn.out_proj.weight"] = TransposeOf(Untile(TransposeOf(F(t, b + "ssm_out.weight"), d), K, R, dv), Hv * dv);
            }
            else
            {
                string sa = p + "self_attn.";
                w[sa + "q_proj.weight"] = F(t, b + "attn_q.weight");
                w[sa + "k_proj.weight"] = F(t, b + "attn_k.weight");
                w[sa + "v_proj.weight"] = F(t, b + "attn_v.weight");
                w[sa + "o_proj.weight"] = F(t, b + "attn_output.weight");
                w[sa + "q_norm.weight"] = MinusOne(F(t, b + "attn_q_norm.weight"));
                w[sa + "k_norm.weight"] = MinusOne(F(t, b + "attn_k_norm.weight"));
                w[sa + "indexer.index_qk_proj.weight"] = Concat(F(t, b + "indexer.q_proj.weight"), F(t, b + "indexer.k_proj.weight"));
                w[sa + "indexer.q_layernorm.weight"] = MinusOne(F(t, b + "indexer.q_norm.weight"));
                w[sa + "indexer.k_layernorm.weight"] = MinusOne(F(t, b + "indexer.k_norm.weight"));
            }
        }
    }

    /// <summary>Stacked expert tensors (<c>[E, out, in]</c> row-major in torch order) back to per-expert HF names, which the trunk fuses.</summary>
    private static void Experts(Dictionary<string, Tensor> t, string b, string p, Qwen4Config cfg, Dictionary<string, float[]> w)
    {
        int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, d = cfg.HiddenSize;
        float[] gate = F(t, b + "ffn_gate_exps.weight"), up = F(t, b + "ffn_up_exps.weight"), down = F(t, b + "ffn_down_exps.weight");
        int gu = I * d;
        for (int e = 0; e < E; e++)
        {
            w[p + $"mlp.experts.{e}.gate_proj.weight"] = gate[(e * gu)..((e + 1) * gu)];
            w[p + $"mlp.experts.{e}.up_proj.weight"] = up[(e * gu)..((e + 1) * gu)];
            w[p + $"mlp.experts.{e}.down_proj.weight"] = down[(e * gu)..((e + 1) * gu)];
        }
    }

    private static float[] F(Dictionary<string, Tensor> t, string key)
    {
        if (!t.TryGetValue(key, out Tensor? tensor)) throw new InvalidDataException($"The qwen4exp GGUF has no tensor '{key}'.");
        if (tensor.DType != DType.F32) throw new InvalidDataException($"The qwen4exp GGUF tensor '{key}' is {tensor.DType}; this reader takes F32.");
        return tensor.AsReadOnlySpan<float>().ToArray();
    }

    private static float[] MinusOne(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] -= 1f;
        return x;
    }

    private static float[] Negate(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = -x[i];
        return x;
    }

    private static float[] Log(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Log(x[i]);
        return x;
    }

    private static float[] Concat(float[] a, float[] b) => [.. a, .. b];

    /// <summary>Converter's tiled V-head order back to the grouped order the trunk reads. Rows are <c>[K*R*hd]</c> blocks, tiled as <c>[R, K]</c>.</summary>
    private static float[] Untile(float[] x, int K, int R, int hd)
    {
        int blockLen = hd * (x.Length / (K * R * hd));
        float[] o = new float[x.Length];
        for (int i = 0; i < R; i++)
            for (int j = 0; j < K; j++)
                Array.Copy(x, (i * K + j) * blockLen, o, (j * R + i) * blockLen, blockLen);
        return o;
    }

    /// <summary>Transposes a row-major <c>[rows, cols]</c> matrix; <paramref name="rows"/> is the row count.</summary>
    private static float[] TransposeOf(float[] x, int rows)
    {
        int cols = x.Length / rows;
        float[] o = new float[x.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                o[c * rows + r] = x[r * cols + c];
        return o;
    }
}
