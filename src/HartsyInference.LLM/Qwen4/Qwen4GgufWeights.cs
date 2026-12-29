using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads a <c>qwen4exp</c> GGUF (llama.cpp's <c>conversion/qwen4exp.py</c> layout) into the trunk's <see cref="Qwen4Weights"/>.
/// The projections stay packed: each is a row view of the mapped GGUF tensor (a row is whole quant blocks, so a row range is a byte
/// range), the stacked experts are per-expert views, and the n-gram table is decoded one row at a time by the PLE layer. Only the
/// small host tensors (norms, the gated-residual parameters, the indexer and the PLE projections) are widened to F32.
/// The converter's tiled value heads are permuted to grouped order here, at load (value, z, beta and alpha rows, conv, A_log, dt bias,
/// and the columns of out_proj, through the helpers Qwen35Model shares), so the trunk never permutes at run time.</summary>
internal static class Qwen4GgufWeights
{
    private const string Prefix = "model.language_model.";

    /// <exception cref="InvalidDataException">A tensor is missing, or the layout does not match <paramref name="cfg"/>.</exception>
    internal static unsafe Qwen4Weights Load(string ggufPath, Qwen4Config cfg, bool readTablesOnDemand = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(ggufPath);
        GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(ggufPath);
        // The mapping backs every packed matrix and the table rows, so it is owned by the weights and released with the model.
        List<IDisposable> owned = [handle];
        try
        {
            Dictionary<string, Tensor> t = GgufModelLoader.RelabelRank2ToPyTorchOrder(handle.Weights);
            Dictionary<string, float[]> w = new(StringComparer.Ordinal);
            Dictionary<string, Tensor> m = new(StringComparer.Ordinal);
            Convert(t, cfg, w, m, owned);
            Tensor? pleTable = cfg.PleLayers.Length == 0 ? null : Raw(t, "per_layer_token_embd.weight");
            Dictionary<string, IRowTable> rows = PleRows(handle.Metadata, pleTable, cfg);
            if (!readTablesOnDemand)
            {
                // LIFO release stops the warm-up threads before unmapping their tables.
                if (pleTable is not null)
                    owned.Add(Qwen4PleWarmup.Begin((byte*)pleTable.DataPointer, pleTable.DType.ComputeByteCount(pleTable.ElementCount),
                        rows.Values.First().MarkResident));
                Tensor embedding = Raw(t, "token_embd.weight");
                owned.Add(Qwen4PleWarmup.Begin((byte*)embedding.DataPointer, embedding.DType.ComputeByteCount(embedding.ElementCount),
                    label: "token embedding"));
            }
            return Qwen4ReferenceModel.Assemble(cfg, w, m, rows, owned);
        }
        catch
        {
            // LIFO: borrowed tensor views must die before the checkpoint mapping they view.
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
            throw;
        }
    }

    /// <summary>The row width of <c>per_layer_token_embd.weight</c>, the per-head PLE width, or 0 when the checkpoint has no per-layer table.
    /// <see cref="Qwen4GgufConfig.Read"/> takes it as its <c>pleTableWidth</c>.</summary>
    internal static long PleTableWidth(IReadOnlyDictionary<string, Tensor> ggufWeights)
    {
        Dictionary<string, Tensor> t = GgufModelLoader.RelabelRank2ToPyTorchOrder(ggufWeights);
        return t.TryGetValue("per_layer_token_embd.weight", out Tensor? table) ? table.Shape[1] : 0;
    }

    private static void Convert(Dictionary<string, Tensor> t, Qwen4Config cfg, Dictionary<string, float[]> w, Dictionary<string, Tensor> m, List<IDisposable> owned)
    {
        int n = cfg.HcCount, d = cfg.HiddenSize, r = cfg.HcLowRank, W = n * d;
        int K = cfg.LinearNumKeyHeads, Hv = cfg.LinearNumValueHeads, dk = cfg.LinearKeyHeadDim, dv = cfg.LinearValueHeadDim;
        int R = Hv / K;

        m[Prefix + "embed_tokens.weight"] = Raw(t, "token_embd.weight");
        m["lm_head.weight"] = Raw(t, "output.weight");
        w[Prefix + "hyper_connection_mixer.hc_norm.weight"] = MinusOne(F(t, "output_hc_norm.weight"));
        w[Prefix + "hyper_connection_mixer.input_mix_weight_down.weight"] = F(t, "output_hc_down.weight");
        w[Prefix + "hyper_connection_mixer.input_mix_weight_up.weight"] = F(t, "output_hc_up.weight");
        PackedGatedResidual(m, Prefix + "hyper_connection_mixer.", Raw(t, "output_hc_down.weight"), null, Raw(t, "output_hc_up.weight"));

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
                Tensor packedDownInject = Raw(t, b + $"hc_{tag}_down_inject.weight");
                PackedGatedResidual(m, p + hc, packedDownInject.SliceRows(0, r), packedDownInject.SliceRows(r, n), Raw(t, b + $"hc_{tag}_up.weight"));
            }

            m[p + "mlp.gate.weight"] = Raw(t, b + "ffn_gate_inp.weight");
            m[p + "mlp.shared_expert_gate.weight"] = Raw(t, b + "ffn_gate_inp_shexp.weight").Reshape(new TensorShape(1, d));
            m[p + "mlp.shared_expert.gate_proj.weight"] = Raw(t, b + "ffn_gate_shexp.weight");
            m[p + "mlp.shared_expert.up_proj.weight"] = Raw(t, b + "ffn_up_shexp.weight");
            m[p + "mlp.shared_expert.down_proj.weight"] = Raw(t, b + "ffn_down_shexp.weight");
            Experts(t, b, p, cfg, m);

            if (cfg.IsLinear(i))
            {
                List<Tensor> grouped = [];
                string la = p + "linear_attn.";
                // attn_qkv_gate = [qk | v | z] rows; the value rows are tiled and permuted to grouped order here (whole rows, so exact when packed).
                Tensor qkvGate = Raw(t, b + "attn_qkv_gate.weight");
                int qkRows = 2 * K * dk, vRows = Hv * dv;
                m[la + "in_proj_qk.weight"] = qkvGate.SliceRows(0, qkRows);
                m[la + "in_proj_v.weight"] = Qwen35Model.UntileRows(qkvGate.SliceRows(qkRows, vRows), 0, K, R, dv, grouped);
                m[la + "in_proj_z.weight"] = Qwen35Model.UntileRows(qkvGate.SliceRows(qkRows + vRows, vRows), 0, K, R, dv, grouped);
                // ssm_beta_alpha = [beta | alpha] rows, both tiled, BF16 on disk: widened (small).
                float[] betaAlpha = F(t, b + "ssm_beta_alpha.weight");
                m[la + "in_proj_b.weight"] = Qwen4ReferenceModel.Matrix(Untile(betaAlpha[..(Hv * d)], K, R, 1), Hv, d, owned);
                m[la + "in_proj_a.weight"] = Qwen4ReferenceModel.Matrix(Untile(betaAlpha[(Hv * d)..], K, R, 1), Hv, d, owned);
                // ssm_out is [d, Hv*dv] with tiled columns. A Q8_0 one may keep its blocks (numerics.qwen4SsmOutQ8: a head's columns are
                // whole blocks, and Q8_0 is the one type the output projection reads with its F32 input, OutProjection); any other type, or
                // the setting off, is widened to F16 by the permutation.
                Tensor ssmOut = Raw(t, b + "ssm_out.weight");
                m[la + "out_proj.weight"] = Qwen35Model.UntileColumns(ssmOut, K, R, dv, grouped,
                    keepWholeBlocks: EngineKnobs.Qwen4SsmOutQ8.Value && ssmOut.DType == DType.Q8_0);

                float[] conv = F(t, b + "ssm_conv1d.weight");
                int convQk = 2 * K * dk * cfg.LinearConvKernel;
                w[la + "conv1d.weight"] = Concat(conv[..convQk], Untile(conv[convQk..], K, R, dv));
                // ssm_a = -exp(A_log); the trunk takes A_log.
                w[la + "A_log"] = Untile(Log(Negate(F(t, b + "ssm_a"))), K, R, 1);
                w[la + "dt_bias"] = Untile(F(t, b + "ssm_dt.bias"), K, R, 1);
                w[la + "norm.weight"] = F(t, b + "ssm_norm.weight");
                owned.AddRange(grouped);
            }
            else
            {
                string sa = p + "self_attn.";
                m[sa + "q_proj.weight"] = Raw(t, b + "attn_q.weight");
                m[sa + "k_proj.weight"] = Raw(t, b + "attn_k.weight");
                m[sa + "v_proj.weight"] = Raw(t, b + "attn_v.weight");
                m[sa + "o_proj.weight"] = Raw(t, b + "attn_output.weight");
                w[sa + "q_norm.weight"] = MinusOne(F(t, b + "attn_q_norm.weight"));
                w[sa + "k_norm.weight"] = MinusOne(F(t, b + "attn_k_norm.weight"));
                w[sa + "indexer.index_qk_proj.weight"] = Concat(F(t, b + "indexer.q_proj.weight"), F(t, b + "indexer.k_proj.weight"));
                w[sa + "indexer.q_layernorm.weight"] = MinusOne(F(t, b + "indexer.q_norm.weight"));
                w[sa + "indexer.k_layernorm.weight"] = MinusOne(F(t, b + "indexer.k_norm.weight"));
            }
        }

        // The PLE layer's projections are host code (small, widened); the converter writes them on the layer's block as ple_*.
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

    /// <summary>A gated residual's projections as the file stores them, when that is Q8_0 (<see cref="Qwen4Model.PackedSuffix"/> keys): a device
    /// stage reads them packed, which gives the values of the F32 decode in <c>w</c> from a quarter of the bytes. Other types keep the F32
    /// tensors only.</summary>
    private static void PackedGatedResidual(Dictionary<string, Tensor> m, string hc, Tensor down, Tensor? inject, Tensor up)
    {
        if (down.DType != DType.Q8_0 || up.DType != DType.Q8_0 || inject is not null && inject.DType != DType.Q8_0) return;
        m[hc + "input_mix_weight_down" + Qwen4Model.PackedSuffix] = down;
        m[hc + "input_mix_weight_up" + Qwen4Model.PackedSuffix] = up;
        if (inject is not null) m[hc + "block_inject_weight" + Qwen4Model.PackedSuffix] = inject;
    }

    /// <summary>The stacked expert tensors as per-expert packed views (<see cref="StackedExperts.Split"/>), under the names the trunk reads.
    /// Gate and up are separate tensors in the GGUF, so the trunk runs them as two projections.</summary>
    private static void Experts(Dictionary<string, Tensor> t, string b, string p, Qwen4Config cfg, Dictionary<string, Tensor> m)
    {
        int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, d = cfg.HiddenSize;
        string mp = p + "mlp.experts.";
        StackedExperts.Split(m, Raw(t, b + "ffn_gate_exps.weight"), mp + "{0}.gate_proj.weight", E, I, d);
        StackedExperts.Split(m, Raw(t, b + "ffn_up_exps.weight"), mp + "{0}.up_proj.weight", E, I, d);
        StackedExperts.Split(m, Raw(t, b + "ffn_down_exps.weight"), mp + "{0}.down_proj.weight", E, d, I);
    }

    /// <summary>The n-gram table and its integer buffers, keyed as the PLE layer reads them. The GGUF stores one table, so one PLE layer is read.</summary>
    /// <param name="table">The per-layer token table, <c>[rows, per-head width]</c> in PyTorch order; null when the config has no PLE layers.</param>
    internal static Dictionary<string, IRowTable> PleRows(GgufMetadata m, Tensor? table, Qwen4Config cfg)
    {
        Dictionary<string, IRowTable> rows = new(StringComparer.Ordinal);
        if (cfg.PleLayers.Count() == 0) return rows;
        if (table is null) throw new InvalidDataException("The qwen4exp GGUF has PLE layers but no per_layer_token_embd.weight.");
        if (cfg.PleLayers.Count() != 1) throw new NotSupportedException("The qwen4exp GGUF stores one n-gram table; several PLE layers are not read yet.");
        string ek = Prefix + $"layers.{cfg.PleLayers.First()}.ple.ple_embedding.";
        Dictionary<string, long[]> i64 = new(StringComparer.Ordinal)
        {
            [ek + "layer_multipliers"] = I64(m, $"{Qwen4GgufArchitecture.Of(m)}.ple.layer_multipliers"),
            [ek + "ngram_heads_offsets"] = I64(m, $"{Qwen4GgufArchitecture.Of(m)}.ple.head_offsets"),
            [ek + "ngram_heads_vocab_sizes"] = I64(m, $"{Qwen4GgufArchitecture.Of(m)}.ple.head_vocab_sizes"),
        };
        // Rows are decoded from the mapping when the PLE layer reads them: the whole table is ~160M rows, never F32 in host memory.
        GgufRowTable source = new(table, (int)table.Shape[0], (int)table.Shape[1], i64);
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

    /// <summary>One GGUF table seen through the PLE layer's reads: rows decoded on demand from the mapped tensor, and the integer buffers from the metadata.</summary>
    private sealed unsafe class GgufRowTable : IRowTable
    {
        private const int PrefetchBatch = 64;

        private readonly Tensor _table;
        private bool _resident;
        private readonly int _rowCount, _rowWidth;
        private readonly Dictionary<string, long[]> _i64;

        public GgufRowTable(Tensor table, int rowCount, int rowWidth, Dictionary<string, long[]> i64)
        {
            if (table.DType != DType.F32)
            {
                if (!table.DType.IsQuantized || !GgufCodecRegistry.Supports(table.DType))
                    throw new NotSupportedException($"The qwen4exp n-gram table is {table.DType}; the GGUF reader has no codec for it.");
                if (rowWidth % table.DType.BlockElementCount != 0)
                    throw new NotSupportedException($"The {table.DType} n-gram table has rows of {rowWidth} values, which are not whole {table.DType.BlockElementCount}-value blocks.");
            }
            _table = table; _rowCount = rowCount; _rowWidth = rowWidth; _i64 = i64;
        }

        public int[] ShapeOf(string key) => [_rowCount, _rowWidth];

        public long[] ReadI64(string key) => _i64[key];

        public bool ConcurrentReads => true;

        public float[] ReadRowsF32(string key, long firstRow, int count, out int width)
        {
            width = _rowWidth;
            if ((ulong)firstRow + (ulong)count > (ulong)_rowCount) throw new ArgumentOutOfRangeException(nameof(firstRow), "n-gram rows past the table.");
            float[] data = new float[(long)count * _rowWidth];
            if (_table.DType == DType.F32)
            {
                _table.AsReadOnlySpan<float>().Slice((int)(firstRow * _rowWidth), count * _rowWidth).CopyTo(data);
                return data;
            }
            // Rows are whole blocks, so a row range is a contiguous byte range of the mapping.
            fixed (float* dst = data) GgufCodecRegistry.Get(_table.DType).DequantizeToF32(RowPointer(firstRow), dst, (long)count * _rowWidth);
            return data;
        }

        public void ReadRowF32(string key, long row, Span<float> destination)
        {
            if ((ulong)row >= (ulong)_rowCount) throw new ArgumentOutOfRangeException(nameof(row), "n-gram row past the table.");
            if (destination.Length != _rowWidth) throw new ArgumentException($"The destination holds {destination.Length} values, not the row width {_rowWidth}.", nameof(destination));
            if (_table.DType == DType.F32)
            {
                _table.AsReadOnlySpan<float>().Slice((int)(row * _rowWidth), _rowWidth).CopyTo(destination);
                return;
            }
            fixed (float* dst = destination) GgufCodecRegistry.Get(_table.DType).DequantizeToF32(RowPointer(row), dst, _rowWidth);
        }

        public void MarkResident() => Volatile.Write(ref _resident, true);

        public bool PrefetchRows(string key, ReadOnlySpan<long> rows)
        {
            if (Volatile.Read(ref _resident)) return true;
            long rowBytes = RowBytes;
            bool taken = true, any = false;
            Span<(nint Start, long Length)> batch = stackalloc (nint, long)[PrefetchBatch];
            int filled = 0;
            for (int i = 0; i < rows.Length; i++)
            {
                // A negative or out-of-table index is a slot the layer leaves empty or refuses when it reads it; there is nothing to hint.
                if ((ulong)rows[i] >= (ulong)_rowCount) continue;
                batch[filled++] = ((nint)RowPointer(rows[i]), rowBytes);
                if (filled < PrefetchBatch && i + 1 < rows.Length) continue;
                taken &= HostMemoryPrefetch.Prefetch(batch[..filled]);
                any = true;
                filled = 0;
            }
            if (filled > 0)
            {
                taken &= HostMemoryPrefetch.Prefetch(batch[..filled]);
                any = true;
            }
            return any && taken;
        }

        private long RowBytes => _table.DType == DType.F32 ? (long)_rowWidth * 4 : (long)_rowWidth / _table.DType.BlockElementCount * _table.DType.BlockByteSize;

        private byte* RowPointer(long row) => (byte*)_table.DataPointer + row * RowBytes;
    }

    private static Tensor Raw(Dictionary<string, Tensor> t, string key) =>
        t.TryGetValue(key, out Tensor? tensor) ? tensor : throw new InvalidDataException($"The qwen4exp GGUF has no tensor '{key}'.");

    /// <summary>The tensor as host F32: F32 is copied, anything else is widened (BF16 cast, quantized dequantized).</summary>
    private static float[] F(Dictionary<string, Tensor> t, string key)
    {
        Tensor tensor = Raw(t, key);
        if (tensor.DType == DType.F32) return tensor.AsReadOnlySpan<float>().ToArray();
        using Tensor wide = tensor.DType.IsQuantized ? GgufDequantizer.Dequantize(tensor, DType.F32) : tensor.CastTo(DType.F32);
        return wide.AsReadOnlySpan<float>().ToArray();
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
}
