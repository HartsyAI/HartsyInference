using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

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
        // The host reference expands every tensor to F32, the n-gram table included, so a checkpoint past the host limit is refused before anything is copied.
        long expandedBytes = t.Values.Sum(x => x.ElementCount) * sizeof(float);
        if (expandedBytes > Qwen4TextModel.MaxHostWeightBytes)
            throw new NotSupportedException($"'{ggufPath}' expands to {expandedBytes >> 20} MiB of F32 on the host; the Qwen4 host reference runs up to "
                + $"{Qwen4TextModel.MaxHostWeightBytes >> 20} MiB. The released 35B-A3B GGUF needs the device path, which is not built.");
        Dictionary<string, float[]> w = new(StringComparer.Ordinal);
        List<IDisposable> owned = [];
        try
        {
            Convert(t, cfg, w);
            Ple(t, cfg, w);
            return Qwen4ReferenceModel.Finish(cfg, w, PleRows(handle.Metadata, t, cfg), owned);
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

    /// <summary>The PLE layer's projections and convolution, and its <c>1+w</c> norms back to <c>w</c>. The converter writes the layer's tensors as
    /// <c>ple_*</c> on its block.</summary>
    private static void Ple(Dictionary<string, Tensor> t, Qwen4Config cfg, Dictionary<string, float[]> w)
    {
        foreach (int layer in cfg.PleLayers)
        {
            string p = Prefix + $"layers.{layer}.ple.", b = $"blk.{layer}.";
            w[p + "key_proj.weight"] = F(t, b + "ple_key.weight");
            w[p + "value_proj.weight"] = F(t, b + "ple_value.weight");
            w[p + "conv1d.weight"] = F(t, b + "ple_conv1d.weight");
            w[p + "norm_key.weight"] = MinusOne(F(t, b + "ple_norm_key.weight"));
            w[p + "norm_query.weight"] = MinusOne(F(t, b + "ple_norm_query.weight"));
            w[p + "norm_conv.weight"] = MinusOne(F(t, b + "ple_norm_conv.weight"));
        }
    }

    /// <summary>The n-gram table and its integer buffers, keyed as the PLE layer reads them. The GGUF stores one table, so one PLE layer is read.</summary>
    private static Dictionary<string, IRowTable> PleRows(GgufMetadata m, Dictionary<string, Tensor> t, Qwen4Config cfg)
    {
        Dictionary<string, IRowTable> rows = new(StringComparer.Ordinal);
        if (cfg.PleLayers.Count() == 0) return rows;
        if (cfg.PleLayers.Count() != 1) throw new NotSupportedException("The qwen4exp GGUF stores one n-gram table; several PLE layers are not read yet.");
        string ek = Prefix + $"layers.{cfg.PleLayers.First()}.ple.ple_embedding.";
        Dictionary<string, long[]> i64 = new(StringComparer.Ordinal)
        {
            [ek + "layer_multipliers"] = I64(m, "qwen4exp.ple.layer_multipliers"),
            [ek + "ngram_heads_offsets"] = I64(m, "qwen4exp.ple.head_offsets"),
            [ek + "ngram_heads_vocab_sizes"] = I64(m, "qwen4exp.ple.head_vocab_sizes"),
        };
        if (!t.TryGetValue("per_layer_token_embd.weight", out Tensor? table))
            throw new InvalidDataException("The qwen4exp GGUF has no per_layer_token_embd.weight.");
        // The table is copied out now (decoded to F32 if the file quantizes it): its tensor views the mapped file, which the caller releases when Load returns.
        float[] data = DecodeTable(table);
        GgufRowTable source = new(data, (int)table.Shape[0], (int)table.Shape[1], i64);
        foreach (string key in i64.Keys) rows[key] = source;
        rows[ek + "ngram_embedding.shard_0.weight"] = source;
        return rows;
    }

    /// <summary>The table as F32, row-major. F32 is copied; a quantized table is decoded by its GGUF codec (the same codec the SSM embedding gather uses).
    /// Rows must be whole codec blocks, since the decode runs over the flat element stream.</summary>
    internal static unsafe float[] DecodeTable(Tensor table)
    {
        if (table.DType == DType.F32) return table.AsReadOnlySpan<float>().ToArray();
        if (!table.DType.IsQuantized || !GgufCodecRegistry.Supports(table.DType))
            throw new NotSupportedException($"The qwen4exp n-gram table is {table.DType}; the GGUF reader has no codec for it.");
        int width = (int)table.Shape[1];
        if (width % table.DType.BlockElementCount != 0)
            throw new NotSupportedException($"The {table.DType} n-gram table has rows of {width} values, which are not whole {table.DType.BlockElementCount}-value blocks.");
        long count = table.ElementCount;
        float[] data = new float[count];
        fixed (float* dst = data) GgufCodecRegistry.Get(table.DType).DequantizeToF32((byte*)table.DataPointer, dst, count);
        return data;
    }

    private static long[] I64(GgufMetadata m, string key)
    {
        if (!m.TryGetValue(key, out object? value) || value is null) throw new InvalidDataException($"The qwen4exp GGUF has no '{key}'.");
        if (value is System.Collections.IEnumerable items and not string)
            return items.Cast<object>().Select(System.Convert.ToInt64).ToArray();
        throw new InvalidDataException($"'{key}' is not an integer array.");
    }

    /// <summary>One GGUF table seen through the PLE layer's reads: its F32 rows, and the integer buffers from the metadata.</summary>
    private sealed class GgufRowTable(float[] data, int rowCount, int rowWidth, Dictionary<string, long[]> i64) : IRowTable
    {
        public int[] ShapeOf(string key) => [rowCount, rowWidth];

        public long[] ReadI64(string key) => i64[key];

        public float[] ReadRowsF32(string key, long firstRow, int count, out int width)
        {
            width = rowWidth;
            return data.AsSpan((int)(firstRow * rowWidth), count * rowWidth).ToArray();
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
