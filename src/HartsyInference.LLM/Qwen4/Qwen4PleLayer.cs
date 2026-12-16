using System.Diagnostics;
using System.Numerics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Reduction;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// One per-layer n-gram embedding block of the Qwen4 reference (<c>Qwen4MoeTextPLELayer</c>, prefill, no packing or padding),
/// at transformers c7dbc44. The token history is prefixed with <c>ngram_size - 1</c> EOS tokens; each n-gram order hashes its
/// tokens (EOS-aware shifts) with the checkpoint's own multipliers and head sizes into one flat table whose rows are read on demand
/// from the shard tensors. The embedding is gated against the stream, then a dilated causal depthwise conv adds local context.
/// </summary>
internal sealed class Qwen4PleLayer
{
    private static readonly ParallelOptions ReadOptions = new() { MaxDegreeOfParallelism = 16 };
    private static readonly long SlowPassTicks = Stopwatch.Frequency / 1000;

    /// <summary>Rows from which the per-row host work of a call runs in parallel.</summary>
    private const int ParallelRows = 16;

    private readonly int _d, _n, _D, _E, _K, _dil, _ngram, _headsPerNgram, _eos, _heads, _width;
    private readonly float _eps;
    private readonly long[] _mult, _headSize, _headOffset;
    private readonly float[] _keyProj, _valueProj, _normKey, _normQuery, _normConv, _conv, _convTaps;   // taps [K, D]: the conv weight transposed
    private readonly IRowTable[] _shardFile;
    private readonly string[] _shardKey;
    private readonly long[] _shardStart;
    private readonly int[] _shardRows;
    private readonly bool _concurrentReads;
    private bool _slowReads;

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
        _convTaps = new float[_conv.Length];
        for (int c = 0; c < _D && _conv.Length == _K * _D; c++)
            for (int j = 0; j < _K; j++) _convTaps[j * _D + c] = _conv[c * _K + j];
        _shardFile = shardFile;
        _shardKey = shardKey;
        _shardStart = shardStart;
        _shardRows = shardRows;
        _concurrentReads = shardFile.All(static f => f.ConcurrentReads);
    }

    /// <summary>The embedding width <c>E</c> the key and value projections read.</summary>
    internal int EmbedDim => _E;

    /// <summary>The conv's taps and its dilation (the n-gram size).</summary>
    internal int ConvKernel => _K;

    /// <inheritdoc cref="ConvKernel"/>
    internal int Dilation => _dil;

    /// <summary>The <c>w</c> of the key, query and conv norms' <c>1 + w</c> gains, <c>[D]</c> each.</summary>
    internal float[] NormKey => _normKey;

    /// <inheritdoc cref="NormKey"/>
    internal float[] NormQuery => _normQuery;

    /// <inheritdoc cref="NormKey"/>
    internal float[] NormConv => _normConv;

    /// <summary>The conv weight tap-major, <c>[kernel, D]</c>.</summary>
    internal float[] ConvTaps => _convTaps;

    /// <summary>Positions the conv reads back over, its own included: <c>(kernel - 1) · dilation + 1</c>.</summary>
    internal int HistoryRows => (_K - 1) * _dil + 1;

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

    /// <summary>The EOS-prefixed token history over the window the new rows read, <c>[ngram - 1 + T]</c>: history positions
    /// <paramref name="start"/>..<paramref name="start"/> + <c>ngram - 1 + T</c> - 1 of the whole <c>[ngram - 1 + ids.Length]</c> history. Row
    /// <c>t</c> reads its own id and the <c>ngram - 1</c> before it, and <see cref="Shift"/> at a position depends only on those (an EOS among
    /// the ids its shift skips over), so the window gives the values the whole history gives, at a cost that does not grow with the
    /// sequence.</summary>
    private long[] HistoryWindow(ReadOnlySpan<int> ids, int start, int T)
    {
        int ctx = _ngram - 1;
        long[] window = new long[ctx + T];
        for (int i = 0; i < window.Length; i++)
        {
            int at = start + i;   // position in the whole history: ctx EOS, then the ids
            window[i] = at < ctx ? _eos : ids[at - ctx];
        }
        return window;
    }

    /// <summary>The n-gram embeddings <c>[T, E]</c> of the new positions <paramref name="start"/>..<c>start + T - 1</c>: the head blocks of every
    /// n-gram order, hashed from the ids and read from the flat table. <paramref name="ids"/> is every id so far, the new ones last. Host work
    /// over the ids only, so it may run before the stream reaches the layer.</summary>
    public float[] Embeddings(ReadOnlySpan<int> ids, int start, int T, IBackend? profile = null)
    {
        if (ids.Length != start + T)
            throw new ArgumentException($"Expected {start + T} ids (the history plus the {T} new rows), got {ids.Length}.", nameof(ids));
        int ctx = _ngram - 1;
        // Window position ctx + t is new row t (whole-history position ctx + start + t).
        long[] history = HistoryWindow(ids, start, T);
        float[] emb = new float[T * _E];
        long[][] shifted = new long[_ngram][];
        using (StageProfiler.Scope historyStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_history"))
        {
            for (int s = 0; s < _ngram; s++) shifted[s] = Shift(history, s);
        }
        using (StageProfiler.Scope rowsStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_rows"))
        {
            long[] flat = new long[T * _heads];
            Array.Fill(flat, -1L);
            for (int order = 2; order <= _ngram; order++)
            {
                int headStart = (order - 2) * _headsPerNgram;
                for (int t = 0; t < T; t++)
                {
                    int p = ctx + t;
                    long mixed = shifted[0][p] * _mult[0];
                    for (int pos = 1; pos < order; pos++) mixed ^= shifted[pos][p] * _mult[pos];
                    for (int h = 0; h < _headsPerNgram; h++)
                    {
                        int j = headStart + h;
                        // ngram_ids = remainder(mixed, head_size) + head_offset; mixed is a XOR of non-negative products.
                        flat[t * _heads + j] = mixed % _headSize[j] + _headOffset[j];
                    }
                }
            }
            ReadRows(flat, emb, profile);
        }
        return emb;
    }

    /// <summary>The PLE output for the <paramref name="x"/> rows <c>[n, D]</c> of the new positions <paramref name="start"/>..<c>start + n - 1</c>:
    /// a delta added to every stream. <paramref name="ids"/> is every id so far, the new ones last; <paramref name="gated"/> holds the
    /// normalized gated values of the earlier positions (<c>start</c> rows) and receives the new ones.</summary>
    /// <param name="device">When given, the key and value projections run on this device instead of the host.</param>
    /// <param name="profile">When given, the layer's parts are timed under <c>diagnostics.stageProfile</c>: <c>qwen4.ple_rows</c> (index
    /// hash, hint and decode, with <c>ple_hint</c> and <c>ple_decode</c> inside), <c>ple_history</c> (the shifted id history),
    /// <c>ple_proj</c>, <c>ple_gate</c> and <c>ple_conv</c>.</param>
    public float[] Forward(float[] x, ReadOnlySpan<int> ids, int start, Qwen4Rows gated, IBackend? profile = null, Qwen4PleDevice? device = null)
    {
        int T = x.Length / _D;
        if (gated.Count != start) throw new ArgumentException($"The PLE history holds {gated.Count} positions, not {start}.", nameof(gated));
        if (ids.Length != start + T) throw new ArgumentException($"Expected {start + T} ids (the history plus the {T} new rows), got " +
            $"{ids.Length}.", nameof(ids));
        float[] emb = Embeddings(ids, start, T, profile);

        // Key and value from the embedding; query from the stream; gate per stream.
        float[] keyN = new float[T * _D], gv = new float[T * _D];
        float[] value;
        using (StageProfiler.Scope projStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_proj"))
        {
            float[] key;
            if (device is null)
            {
                key = Transformer.HostMath.Linear(emb, _keyProj, T, _E, _D);
                value = Transformer.HostMath.Linear(emb, _valueProj, T, _E, _d);
            }
            else
            {
                (key, value) = device.Project(emb, T, _E, _D, _d);
            }
            for (int t = 0; t < T; t++) RmsGroup(key.AsSpan(t * _D, _D), keyN.AsSpan(t * _D, _D), _normKey);
        }
        using (StageProfiler.Scope gateStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_gate"))
        {
            ForRows(T, t =>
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
            });
        }

        float[] output = new float[T * _D];
        using (StageProfiler.Scope convStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_conv"))
        {
            // The normalized gated values join the history; the dilated causal conv reads back over it, SiLU, added to the gated values.
            float[] gvn = new float[T * _D];
            ForRows(T, t => RmsGroup(gv.AsSpan(t * _D, _D), gvn.AsSpan(t * _D, _D), _normConv));
            gated.AddRows(gvn);
            ForRows(T, t => ConvRow(gated, start + t, gv.AsSpan(t * _D, _D), output.AsSpan(t * _D, _D)));
        }
        return output;
    }

    /// <summary>The layer over <paramref name="T"/> new rows with every step after the table reads on <paramref name="be"/>: the stream
    /// <paramref name="x"/> (<c>[T, n, d]</c>, consumed) comes back with the PLE delta added, as
    /// <see cref="Forward(float[], ReadOnlySpan{int}, int, Qwen4Rows, IBackend?, Qwen4PleDevice?)"/> computes it. Only the <c>[T, n]</c> gate logits
    /// (for the signed square root) and the conv window the next call reads come to the host.</summary>
    /// <param name="emb">The rows' n-gram embeddings (<see cref="Embeddings"/>), <c>[T, E]</c>.</param>
    public Tensor ForwardRows(IBackend be, Tensor x, float[] emb, int T, int start, Qwen4Rows gated, Qwen4PleTensors w)
    {
        if (gated.Count != start) throw new ArgumentException($"The PLE history holds {gated.Count} positions, not {start}.", nameof(gated));
        if (emb.Length != T * _E) throw new ArgumentException($"Expected {T * _E} embedding values, got {emb.Length}.", nameof(emb));
        using Tensor stream = x;
        using StageProfiler.Scope rowsScope = StageProfiler.Begin(be, "qwen4", "ple_device");
        // Device tensors change shape only by IntoShape (a move); a Reshape view would read the device copy back.
        TensorShape rows3 = new(T, _n, _d);
        Tensor keyRows = new(new TensorShape(T, _D), DType.F32);
        using Tensor value = new(new TensorShape(T, _d), DType.F32);
        using (StageProfiler.Begin(be, "qwen4", "ple_proj"))
        using (Tensor embT = Transformer.HostMath.Tensor(emb, T, _E))
        {
            be.Linear(keyRows, embT, w.Key, null);
            be.Linear(value, embT, w.Value, null);
        }
        using Tensor key = keyRows.IntoShape(rows3);
        StageProfiler.Scope gateScope = StageProfiler.Begin(be, "qwen4", "ple_gate");
        using Tensor keyN = GroupRms(be, key, w.NormKey, w.Ones, T);
        using Tensor query = GroupRms(be, stream, w.NormQuery, w.Ones, T);

        // The gate per row and stream: sign(g) * sqrt(max(|g|, 1e-6)) of the scaled dot, through a sigmoid, on the host (T x n values).
        float[] gates = new float[T * _n];
        using (Tensor dots = new(new TensorShape(T * _n), DType.F32))
        {
            be.SumProducts(dots, keyN, query, SumProductsSpec.PerRow((long)T * _D, _d, ProductTerms.Dot));
            dots.AsReadOnlySpan<float>().CopyTo(gates);
        }
        gateScope.Dispose();
        float rootD = MathF.Sqrt(_d);
        for (int i = 0; i < gates.Length; i++)
        {
            float gate = gates[i] / rootD;
            float mag = MathF.Sqrt(MathF.Max(MathF.Abs(gate), 1e-6f));
            gate = gate > 0 ? mag : gate < 0 ? -mag : 0f;
            gates[i] = 1f / (1f + MathF.Exp(-gate));
        }
        // gv[t, g] = sig[t, g] * value[t]: the post term of HcPostMix with a zero comb (the stream it then reads adds exact zeros).
        using Tensor gv = new(rows3, DType.F32);
        using (Tensor comb = new(new TensorShape(T, _n, _n), DType.F32))
        using (Tensor sig = Transformer.HostMath.Tensor(gates, T, _n))
        {
            comb.AsSpan<float>().Clear();
            be.HcPostMix(gv, value, stream, sig, comb);
        }
        // The dilated causal conv over the window the history holds and the new rows; a position before the sequence reads zeros. Each
        // channel sums its taps oldest first, as ConvRow does.
        using StageProfiler.Scope convScope = StageProfiler.Begin(be, "qwen4", "ple_conv");
        int reach = (_K - 1) * _dil;
        TensorShape flat = new(T, _D);
        using Tensor window = new(new TensorShape(reach + T, _D), DType.F32);
        using (Tensor gvn = GroupRms(be, gv, w.NormConv, w.Ones, T).IntoShape(flat))
        using (Tensor past = Transformer.HostMath.Tensor(PastWindow(gated, start, reach), reach, _D))
            be.Concat(window, [past, gvn], 0);
        // The oldest tap starts the sum (0 + w x is w x); each later one adds its product.
        TensorShape taps = new(1, T, _D);
        Tensor? acc = null;
        try
        {
            for (int j = 0; j < _K; j++)
            {
                using Tensor tap = new(taps, DType.F32);
                be.SliceRows(tap, window, reach - (_K - 1 - j) * _dil);
                Tensor next = new(taps, DType.F32);
                if (acc is null) be.AffineBroadcastLastDim(next, tap, w.Taps[j], null);
                else be.GatedResidualLastDim(next, acc, tap, w.Taps[j]);
                acc?.Dispose();
                acc = next;
            }
            Tensor actRows = new(taps, DType.F32);
            be.Silu(actRows, acc!);
            using Tensor act = actRows.IntoShape(rows3);
            using Tensor delta = new(rows3, DType.F32);
            be.Add(delta, gv, act);
            Tensor output = new(rows3, DType.F32);
            try
            {
                be.Add(output, stream, delta);
                // The next call's conv reads back `reach` rows: only those are kept.
                int tail = Math.Min(T, reach);
                using Tensor last = new(new TensorShape(tail, _D), DType.F32);
                be.SliceRows(last, window, reach + T - tail);
                gated.AddTail(T, last.AsReadOnlySpan<float>());
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }
        finally
        {
            acc?.Dispose();
        }
    }

    /// <summary>The weights <see cref="ForwardRows"/> reads as new host F32 tensors (a device backend uploads them once); the caller owns them.
    /// <paramref name="key"/> and <paramref name="value"/> are the projections when the trunk already holds them as tensors.</summary>
    public Qwen4PleTensors CreateTensors(Tensor? key, Tensor? value)
    {
        Tensor[] taps = new Tensor[_K];
        for (int j = 0; j < _K; j++) taps[j] = Transformer.HostMath.Tensor(_convTaps.AsSpan(j * _D, _D), _D);
        return new Qwen4PleTensors(key ?? Transformer.HostMath.Tensor(_keyProj, _D, _E), value ?? Transformer.HostMath.Tensor(_valueProj, _d, _E),
            Folded(_normKey), Folded(_normQuery), Folded(_normConv), Transformer.HostMath.Tensor(Enumerable.Repeat(1f, _d).ToArray(), _d), taps);
    }

    private Tensor Folded(float[] w)
    {
        float[] one = new float[_D];
        for (int c = 0; c < _D; c++) one[c] = 1f + w[c];
        return Transformer.HostMath.Tensor(one, _D);
    }

    /// <summary>RMSNorm over each <c>d</c>-group of the <c>[T, n, d]</c> rows of <paramref name="x"/> (borrowed), then the folded <c>(1 + w)</c>
    /// over the full <c>D</c> vector, as <see cref="RmsGroup"/>; the result is <c>[1, T, D]</c>. <paramref name="ones"/> is the <c>[d]</c> unit
    /// gain of the per-group norm.</summary>
    private Tensor GroupRms(IBackend be, Tensor x, Tensor folded, Tensor ones, int T)
    {
        Tensor normed = new(new TensorShape(T, _n, _d), DType.F32);
        be.RmsNorm(normed, x, ones, _eps);
        using Tensor wide = normed.IntoShape(new TensorShape(1, T, _D));
        Tensor y = new(new TensorShape(1, T, _D), DType.F32);
        be.AffineBroadcastLastDim(y, wide, folded, null);
        return y;
    }

    /// <summary>The <paramref name="reach"/> normalized gated rows before <paramref name="start"/>, oldest first; zeros before the
    /// sequence.</summary>
    private float[] PastWindow(Qwen4Rows gated, int start, int reach)
    {
        float[] past = new float[(long)reach * _D];
        for (int r = Math.Max(0, start - reach); r < start; r++) gated.Row(r).CopyTo(past.AsSpan((reach - (start - r)) * _D, _D));
        return past;
    }

    /// <summary>Runs <paramref name="row"/> for each of <paramref name="rows"/> rows: in parallel for a prefill, inline for a decode step.
    /// Every row writes only its own output, so the result does not depend on the split.</summary>
    private static void ForRows(int rows, Action<int> row)
    {
        if (rows < ParallelRows)
        {
            for (int t = 0; t < rows; t++) row(t);
            return;
        }
        Parallel.For(0, rows, ReadOptions, row);
    }

    /// <summary>The dilated causal conv at <paramref name="position"/> over the normalized gated history, SiLU, added to the position's
    /// gated values <paramref name="gv"/>. Each channel sums its taps oldest first, as the scalar loop it replaces did, so the result is the same
    /// to the bit; the taps run as vectors over the channels.</summary>
    private void ConvRow(Qwen4Rows gated, int position, ReadOnlySpan<float> gv, Span<float> output)
    {
        Span<float> s = output;
        s.Clear();
        int lanes = Vector<float>.Count;
        for (int j = 0; j < _K; j++)
        {
            int src = position - (_K - 1 - j) * _dil;
            if (src < 0) continue;
            ReadOnlySpan<float> row = gated.Row(src), w = _convTaps.AsSpan(j * _D, _D);
            int c = 0;
            for (; c <= _D - lanes; c += lanes)
                (new Vector<float>(s[c..]) + new Vector<float>(w[c..]) * new Vector<float>(row[c..])).CopyTo(s[c..]);
            for (; c < _D; c++) s[c] += w[c] * row[c];
        }
        for (int c = 0; c < _D; c++) s[c] = gv[c] + s[c] / (1f + MathF.Exp(-s[c]));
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

    /// <summary>Fills <paramref name="emb"/> slot <c>i</c> (<c>width</c> values) from table row <c>flat[i]</c>; a negative index leaves the slot zero.
    /// Rows are independent, so the reads overlap when the table allows it and the result does not depend on their order.</summary>
    private void ReadRows(long[] flat, float[] emb, IBackend? profile)
    {
        int count = flat.Length;
        bool hinted;
        using (StageProfiler.Scope hintStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_hint"))
        {
            // A taken hint queues every page read at once, and the decode after it is a few microseconds; a table that knows it is resident takes it for free.
            hinted = _shardKey.Length == 1 && _shardFile[0].PrefetchRows(_shardKey[0], flat);
        }
        using StageProfiler.Scope decodeStage = profile is null ? default : StageProfiler.Begin(profile, "qwen4", "ple_decode");
        // Without a hint the decodes overlap, but only once serial passes have proved slow: a pass over resident rows costs less than the hand-off to the pool.
        bool overlap = !hinted && count > 1 && _concurrentReads && Volatile.Read(ref _slowReads);
        long begin = Stopwatch.GetTimestamp();
        if (overlap) Parallel.For(0, count, ReadOptions, i => ReadSlot(flat, emb, i));
        else for (int i = 0; i < count; i++) ReadSlot(flat, emb, i);
        Volatile.Write(ref _slowReads, Stopwatch.GetTimestamp() - begin > SlowPassTicks);
    }

    private void ReadSlot(long[] flat, float[] emb, int i)
    {
        if (flat[i] >= 0) ReadRow(flat[i], emb.AsSpan(i * _width, _width));
    }

    /// <summary>Copies the flat table row <paramref name="flat"/> into <paramref name="dst"/>, reading it from its shard.</summary>
    private void ReadRow(long flat, Span<float> dst)
    {
        for (int k = 0; k < _shardKey.Length; k++)
        {
            long local = flat - _shardStart[k];
            if (local < 0 || local >= _shardRows[k]) continue;
            _shardFile[k].ReadRowF32(_shardKey[k], local, dst);
            return;
        }
        throw new ArgumentOutOfRangeException(nameof(flat), $"Table row {flat} is outside the n-gram table.");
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
