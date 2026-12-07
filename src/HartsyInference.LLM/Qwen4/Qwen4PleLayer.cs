namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// One per-layer n-gram embedding block of the Qwen4 reference (<c>Qwen4MoeTextPLELayer</c>, prefill, no packing or padding),
/// at transformers c7dbc44. The token history is prefixed with <c>ngram_size - 1</c> EOS tokens; each n-gram order hashes its
/// tokens (EOS-aware shifts) with the checkpoint's own multipliers and head sizes into one flat table whose rows are read on demand
/// from the shard tensors. The embedding is gated against the stream, then a dilated causal depthwise conv adds local context.
/// </summary>
internal sealed class Qwen4PleLayer
{
    private readonly int _d, _n, _D, _E, _K, _dil, _ngram, _headsPerNgram, _eos, _heads, _width;
    private readonly float _eps;
    private readonly long[] _mult, _headSize, _headOffset;
    private readonly float[] _keyProj, _valueProj, _normKey, _normQuery, _normConv, _conv;
    private readonly IRowTable[] _shardFile;
    private readonly string[] _shardKey;
    private readonly long[] _shardStart;
    private readonly int[] _shardRows;

    private Qwen4PleLayer(Qwen4Config cfg, Dictionary<string, float[]> w, long[] mult, long[] headSize, long[] headOffset,
        IRowTable[] shardFile, string[] shardKey, long[] shardStart, int[] shardRows, int width, string prefix)
    {
        _d = cfg.HiddenSize;
        _n = cfg.HcCount;
        _D = _n * _d;
        _E = cfg.PleEmbedDim;
        _K = cfg.PleConvKernel;
        _dil = cfg.NgramSize;
        _ngram = cfg.NgramSize;
        _headsPerNgram = cfg.HeadsPerNgram;
        _heads = cfg.PleHeads;
        _eos = cfg.EosTokenId;
        _eps = cfg.RmsNormEps;
        _width = width;
        _mult = mult;
        _headSize = headSize;
        _headOffset = headOffset;
        _keyProj = w[prefix + "key_proj.weight"];
        _valueProj = w[prefix + "value_proj.weight"];
        _normKey = w[prefix + "norm_key.weight"];
        _normQuery = w[prefix + "norm_query.weight"];
        _normConv = w[prefix + "norm_conv.weight"];
        _conv = w[prefix + "conv1d.weight"];
        _shardFile = shardFile;
        _shardKey = shardKey;
        _shardStart = shardStart;
        _shardRows = shardRows;
    }

    /// <summary>Reads one PLE block's buffers, norms, projections and table layout. The table rows stay in their shard files.</summary>
    /// <param name="fileOf">The open file that holds each tensor key.</param>
    public static Qwen4PleLayer Create(Qwen4Config cfg, int layer, Dictionary<string, float[]> w, Dictionary<string, IRowTable> fileOf)
    {
        string prefix = $"model.language_model.layers.{layer}.ple.";
        string ek = prefix + "ple_embedding.";
        long[] mult = fileOf[ek + "layer_multipliers"].ReadI64(ek + "layer_multipliers");
        long[] headSize = fileOf[ek + "ngram_heads_vocab_sizes"].ReadI64(ek + "ngram_heads_vocab_sizes");
        long[] headOffset = fileOf[ek + "ngram_heads_offsets"].ReadI64(ek + "ngram_heads_offsets");
        int heads = cfg.PleHeads;
        if (mult.Length != cfg.NgramSize || headSize.Length != heads || headOffset.Length != heads)
            throw new InvalidDataException($"Layer {layer}: the n-gram buffers do not match ngram_size {cfg.NgramSize} and {heads} heads.");

        List<string> keys = [];
        for (int k = 0; ; k++)
        {
            string key = ek + $"ngram_embedding.shard_{k}.weight";
            if (!fileOf.ContainsKey(key)) break;
            keys.Add(key);
        }
        if (keys.Count == 0)
        {
            string whole = ek + "ngram_embedding.weight";
            if (!fileOf.ContainsKey(whole)) throw new InvalidDataException($"Layer {layer} has no n-gram embedding table.");
            keys.Add(whole);
        }
        IRowTable[] files = new IRowTable[keys.Count];
        long[] starts = new long[keys.Count];
        int[] rows = new int[keys.Count];
        int width = -1;
        long next = 0;
        for (int k = 0; k < keys.Count; k++)
        {
            files[k] = fileOf[keys[k]];
            int[] shape = files[k].ShapeOf(keys[k]);
            if (shape.Length != 2) throw new InvalidDataException($"'{keys[k]}' is not a 2-D table.");
            if (width >= 0 && shape[1] != width) throw new InvalidDataException("The n-gram shards disagree on the row width.");
            width = shape[1];
            starts[k] = next;
            rows[k] = shape[0];
            next += shape[0];
        }
        // The row width must make the per-head embedding exactly ple_embed_dim wide.
        if (width * heads != cfg.PleEmbedDim)
            throw new InvalidDataException($"Layer {layer}: table width {width} x {heads} heads is not ple_embed_dim {cfg.PleEmbedDim}.");

        return new Qwen4PleLayer(cfg, w, mult, headSize, headOffset, files, keys.ToArray(), starts, rows, width, prefix);
    }

    /// <summary>The PLE output for a whole sequence: <c>x</c> is <c>[ids.Length, D]</c> and nothing is carried in.</summary>
    public float[] Forward(float[] x, int[] ids) => Forward(x, ids, 0, new Qwen4Rows(_D));

    /// <summary>The PLE output for the <paramref name="x"/> rows <c>[n, D]</c> of the new positions <paramref name="start"/>..<c>start + n - 1</c>:
    /// a delta added to every stream. <paramref name="ids"/> is every id so far, the new ones last; <paramref name="gated"/> holds the
    /// normalized gated values of the earlier positions (<c>start</c> rows) and receives the new ones.</summary>
    public float[] Forward(float[] x, int[] ids, int start, Qwen4Rows gated)
    {
        int T = x.Length / _D;
        if (gated.Count != start) throw new ArgumentException($"The PLE history holds {gated.Count} positions, not {start}.", nameof(gated));
        if (ids.Length != start + T) throw new ArgumentException($"Expected {start + T} ids (the history plus the {T} new rows), got {ids.Length}.", nameof(ids));
        int ctx = _ngram - 1;
        long[] history = new long[ctx + ids.Length];
        for (int i = 0; i < ctx; i++) history[i] = _eos;
        for (int t = 0; t < ids.Length; t++) history[ctx + t] = ids[t];

        // Per new position, the n-gram embedding [n, E]: the head blocks of every n-gram order, looked up in the flat table.
        float[] emb = new float[T * _E];
        long[][] shifted = new long[_ngram][];
        for (int s = 0; s < _ngram; s++) shifted[s] = Shift(history, s);
        for (int order = 2; order <= _ngram; order++)
        {
            int headStart = (order - 2) * _headsPerNgram;
            for (int t = 0; t < T; t++)
            {
                int p = ctx + start + t;
                long mixed = shifted[0][p] * _mult[0];
                for (int pos = 1; pos < order; pos++) mixed ^= shifted[pos][p] * _mult[pos];
                for (int h = 0; h < _headsPerNgram; h++)
                {
                    int j = headStart + h;
                    // ngram_ids = remainder(mixed, head_size) + head_offset; mixed is a XOR of non-negative products.
                    long flat = mixed % _headSize[j] + _headOffset[j];
                    ReadRow(flat, emb.AsSpan(t * _E + j * _width, _width));
                }
            }
        }

        // Key and value from the embedding; query from the stream; gate per stream.
        float[] keyN = new float[T * _D], value = new float[T * _d], gv = new float[T * _D];
        for (int t = 0; t < T; t++)
        {
            float[] key = MatVec(_keyProj, _D, _E, emb.AsSpan(t * _E, _E));
            RmsGroup(key, keyN.AsSpan(t * _D, _D), _normKey);
            MatVec(_valueProj, _d, _E, emb.AsSpan(t * _E, _E)).CopyTo(value.AsSpan(t * _d, _d));
        }
        for (int t = 0; t < T; t++)
        {
            float[] query = new float[_D];
            RmsGroup(x.AsSpan(t * _D, _D), query, _normQuery);
            for (int g = 0; g < _n; g++)
            {
                float dot = 0;
                for (int c = 0; c < _d; c++) dot += keyN[t * _D + g * _d + c] * query[g * _d + c];
                float gate = dot / MathF.Sqrt(_d);
                float mag = MathF.Sqrt(MathF.Max(MathF.Abs(gate), 1e-6f));
                gate = gate > 0 ? mag : gate < 0 ? -mag : 0f;   // sign(gate) * sqrt(max(|gate|, 1e-6)); a zero gate stays zero
                float sig = 1f / (1f + MathF.Exp(-gate));
                for (int c = 0; c < _d; c++) gv[t * _D + g * _d + c] = sig * value[t * _d + c];
            }
        }

        // The normalized gated values join the history; the dilated causal conv reads back over it, SiLU, added to the gated values.
        float[] gvn = new float[T * _D];
        for (int t = 0; t < T; t++) RmsGroup(gv.AsSpan(t * _D, _D), gvn.AsSpan(t * _D, _D), _normConv);
        gated.AddRows(gvn);
        float[] output = new float[T * _D];
        for (int t = 0; t < T; t++)
        {
            int position = start + t;
            for (int c = 0; c < _D; c++)
            {
                float s = 0;
                for (int j = 0; j < _K; j++)
                {
                    int src = position - (_K - 1 - j) * _dil;
                    if (src >= 0) s += _conv[c * _K + j] * gated.Row(src)[c];
                }
                float silu = s / (1f + MathF.Exp(-s));
                output[t * _D + c] = gv[t * _D + c] + silu;
            }
        }
        return output;
    }

    /// <summary>The token history shifted right by <paramref name="shift"/>, EOS where the source is before the segment start
    /// (<c>_shift_right_ignore_eos</c> without packing).</summary>
    private long[] Shift(long[] tokens, int shift)
    {
        int L = tokens.Length;
        if (shift == 0) return (long[])tokens.Clone();
        long[] result = new long[L];
        long previousEos = -1;   // position of the last EOS strictly before p
        long lastEos = -1;
        for (int p = 0; p < L; p++)
        {
            long segmentStart = previousEos + 1;
            long positionInSegment = p - segmentStart;
            long source = p - shift;
            bool valid = positionInSegment >= shift && source >= 0;
            result[p] = valid ? tokens[source] : _eos;
            if (tokens[p] == _eos) lastEos = p;
            previousEos = lastEos;
        }
        return result;
    }

    /// <summary>Copies the flat table row <paramref name="flat"/> into <paramref name="dst"/>, reading it from its shard.</summary>
    private void ReadRow(long flat, Span<float> dst)
    {
        for (int k = 0; k < _shardKey.Length; k++)
        {
            long local = flat - _shardStart[k];
            if (local < 0 || local >= _shardRows[k]) continue;
            float[] row = _shardFile[k].ReadRowsF32(_shardKey[k], local, 1, out _);
            row.AsSpan(0, _width).CopyTo(dst);
            return;
        }
        throw new ArgumentOutOfRangeException(nameof(flat), $"Table row {flat} is outside the n-gram table.");
    }

    private float[] MatVec(float[] w, int rows, int cols, ReadOnlySpan<float> x)
    {
        float[] y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            float s = 0;
            for (int c = 0; c < cols; c++) s += w[r * cols + c] * x[c];
            y[r] = s;
        }
        return y;
    }

    /// <summary>RMSNorm over each <c>d</c>-group of <paramref name="x"/>, then <c>(1 + w)</c> over the full <c>D</c> vector.</summary>
    private void RmsGroup(ReadOnlySpan<float> x, Span<float> y, float[] weight)
    {
        for (int g = 0; g < _n; g++)
        {
            double ss = 0;
            for (int c = 0; c < _d; c++) ss += (double)x[g * _d + c] * x[g * _d + c];
            float inv = (float)(1.0 / Math.Sqrt(ss / _d + _eps));
            for (int c = 0; c < _d; c++) y[g * _d + c] = x[g * _d + c] * inv * (1f + weight[g * _d + c]);
        }
    }
}
