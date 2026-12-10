using System.Buffers;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Attention;

/// <summary>docs/ATTENTION_CONTRACT.md computed on the host from strided operands of any storage dtype. Callers choose
/// this path explicitly; <see cref="IBackend.Attention"/> refuses a backend without kernel rows. The reference reads
/// tensors through <see cref="Tensor.DataPointer"/> and never calls a legacy entry point, so it cannot recurse.</summary>
public static class AttentionHostReference
{
    /// <summary>Runs <paramref name="call"/>. Device positions need a backend to read them and are refused.</summary>
    /// <exception cref="ArgumentException">The operands disagree on geometry or address memory outside their tensors.</exception>
    public static void Run(in AttentionCall call) => Run(in call, default);

    /// <summary>Runs <paramref name="call"/> and, when <paramref name="lse"/> is not empty, writes each row's natural-log LSE
    /// (§3; −∞ for a fully excluded row) into it as <c>[B, Hq, Sq]</c>. A call that names its own LSE output
    /// (<see cref="AttentionCall.Lse"/>) has it written there, and takes no second one here.</summary>
    /// <exception cref="ArgumentException">The operands disagree on geometry or address memory outside their tensors.</exception>
    public static unsafe void Run(in AttentionCall call, Span<float> lse)
    {
        if (call.Positions.OnDevice)
            throw new AttentionUnsupportedException("The host reference cannot read device positions.");
        AttentionCallValidation.Validate(in call);
        if (call.KvPages is not null && call.SequenceLengths is null)
            throw new AttentionUnsupportedException("The host reference reads contiguous keys and values; gather a paged call's rows first.");
        if (call.Lse is { } named)
        {
            if (!lse.IsEmpty) throw new ArgumentException("The call names its LSE output; pass no second one.", nameof(lse));
            lse = named.AsSpan<float>();
        }
        if (!lse.IsEmpty && lse.Length != (long)call.Batch * call.Heads * call.QueryTokens)
            throw new ArgumentException($"LSE holds {lse.Length} values; [B, Hq, Sq] needs {(long)call.Batch * call.Heads * call.QueryTokens}.",
                nameof(lse));
        if (call.SequenceLengths is { } lengths)
        {
            RunSequences(in call, lengths, lse);
            return;
        }
        AttentionOperand q = call.Query, k = call.Key, v = call.Value, o = call.Output;
        int dqk = call.QkHeadDim, dv = call.ValueHeadDim, group = call.KvGroup;
        int kvLen = call.ValidKvLength;
        AttentionMask mask = call.Mask;
        BiasView bias = BiasView.Of(mask.Bias, call);
        float* sinks = call.Logits.Sinks is null ? null : (float*)call.Logits.Sinks.DataPointer;
        float* slopes = call.Logits.AlibiSlopes is null ? null : (float*)call.Logits.AlibiSlopes.DataPointer;
        float softcap = call.Logits.Softcap;
        double[] scores = ArrayPool<double>.Shared.Rent(Math.Max(1, kvLen));
        double[] acc = ArrayPool<double>.Shared.Rent(dv);
        try
        {
            Compute(in call, q, k, v, o, dqk, dv, group, kvLen, in mask, bias, sinks, slopes, softcap, scores, acc, lse);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(acc);
        }
    }

    /// <summary>A call with a length per sequence is one call per sequence (§2): its own queries, its own keys with its own
    /// valid length, and its own position. Under the causal rule the query rows are the sequence's last ones, so row
    /// <c>j</c> sits at <c>length − Sq + j</c>; a row below position zero attends nothing, and so does every row of an empty
    /// sequence. Such rows are written as zeros with an LSE of −∞. Over paged keys and values each sequence's rows are first
    /// gathered through its line of the page table. Everything is checked before anything is written.</summary>
    private static void RunSequences(in AttentionCall call, int[] lengths, Span<float> lse)
    {
        foreach (AttentionOperand x in (ReadOnlySpan<AttentionOperand>)[call.Query, call.Key, call.Value, call.Output])
            if (x.DType != DType.F32 && x.DType != DType.F16 && x.DType != DType.BF16)
                throw new AttentionUnsupportedException($"The host reference reads and writes F32, F16 and BF16, not {x.DType}.");
        int heads = call.Heads, rows = call.QueryTokens, capacity = call.KeyTokens, dv = call.ValueHeadDim;
        bool causal = call.Mask.Causal;
        AttentionOperand output = call.Output;
        float[] sequenceLse = lse.IsEmpty ? [] : new float[heads * rows];
        int reach = call.KvPages is { } paged ? Math.Min(paged.Pages / call.Batch * paged.PageSize, capacity) : capacity;
        int[] clamped = [.. lengths.Select(l => Math.Clamp(l, 0, reach))];
        // Every line's pages are checked before any sequence's output is written.
        if (call.KvPages is { } checkedPages)
            for (int b = 0; b < call.Batch; b++) CheckPages(call.Key, checkedPages, b, call.Batch, clamped[b]);
        for (int b = 0; b < call.Batch; b++)
        {
            int length = clamped[b];
            int first = causal ? Math.Clamp(rows - length, 0, rows) : length == 0 ? rows : 0;
            for (int h = 0; h < heads; h++)
                for (int r = 0; r < first; r++)
                {
                    for (int c = 0; c < dv; c++) Write(in output, b, h, r, c, 0f);
                    if (!lse.IsEmpty) lse[(b * heads + h) * rows + r] = float.NegativeInfinity;
                }
            int live = rows - first;
            if (live == 0) continue;
            Tensor? keyRows = null, valueRows = null;
            try
            {
                AttentionOperand key, value;
                if (call.KvPages is { } pages)
                {
                    keyRows = GatherPages(call.Key, pages, b, call.Batch, length);
                    valueRows = GatherPages(call.Value, pages, b, call.Batch, length);
                    key = AttentionOperand.HeadMajor(keyRows);
                    value = AttentionOperand.HeadMajor(valueRows);
                }
                else
                {
                    key = Sequence(call.Key, b, 0, capacity);
                    value = Sequence(call.Value, b, 0, capacity);
                }
                AttentionCall one = call with
                {
                    Query = Sequence(call.Query, b, first, live), Key = key, Value = value, Output = Sequence(output, b, first, live),
                    Positions = AttentionPositions.Host(length, causal ? length - rows + first : 0), SequenceLengths = null, Lse = null,
                    KvPages = null,
                };
                Span<float> callLse = lse.IsEmpty ? default : sequenceLse.AsSpan(0, heads * live);
                Run(in one, callLse);
            }
            finally
            {
                keyRows?.Dispose();
                valueRows?.Dispose();
            }
            Span<float> liveLse = lse.IsEmpty ? default : sequenceLse.AsSpan(0, heads * live);
            if (lse.IsEmpty) continue;
            for (int h = 0; h < heads; h++) liveLse.Slice(h * live, live).CopyTo(lse.Slice((b * heads + h) * rows + first, live));
        }
    }

    /// <summary>Throws when sequence <paramref name="b"/>'s first <paramref name="length"/> rows read a page past the stated highest page or the
    /// buffer rows.</summary>
    private static void CheckPages(in AttentionOperand pagesOperand, AttentionKvPages pages, int b, int batch, int length)
    {
        ReadOnlySpan<int> table = pages.Table.AsReadOnlySpan<int>();
        int line = pages.Pages / batch, size = pages.PageSize, held = pagesOperand.Tokens;
        for (int r = 0; r < length; r += size)
        {
            int page = table[b * line + r / size];
            if ((uint)page > (uint)pages.HighestPage || (uint)(page * size + Math.Min(size, length - r) - 1) >= (uint)held)
                throw new ArgumentException($"Sequence {b} reads page {page}, past the stated highest page {pages.HighestPage} or the {held} buffer rows.");
        }
    }

    /// <summary>The first <paramref name="length"/> rows of sequence <paramref name="b"/> of a paged operand, read through its line
    /// of the page table, as a contiguous F32 <c>[1, heads, length, D]</c> tensor.</summary>
    private static Tensor GatherPages(in AttentionOperand pagesOperand, AttentionKvPages pages, int b, int batch, int length)
    {
        ReadOnlySpan<int> table = pages.Table.AsReadOnlySpan<int>();
        int line = pages.Pages / batch, size = pages.PageSize, held = pagesOperand.Tokens;
        Tensor rows = new(new TensorShape(1, pagesOperand.Heads, length, pagesOperand.HeadDim), DType.F32);
        Span<float> dst = rows.AsSpan<float>();
        for (int r = 0; r < length; r++)
        {
            int page = table[b * line + r / size], slot = page * size + r % size;
            if ((uint)page > (uint)pages.HighestPage || (uint)slot >= (uint)held)
                throw new ArgumentException($"Sequence {b} reads page {page}, past the stated highest page {pages.HighestPage} or the {held} buffer rows.");
            for (int h = 0; h < pagesOperand.Heads; h++)
                for (int c = 0; c < pagesOperand.HeadDim; c++)
                    dst[(h * length + r) * pagesOperand.HeadDim + c] = (float)Read(in pagesOperand, 0, h, slot, c);
        }
        return rows;
    }

    /// <summary>Sequence <paramref name="b"/> of an operand, from token <paramref name="firstToken"/>.</summary>
    private static AttentionOperand Sequence(AttentionOperand x, int b, int firstToken, int tokens) =>
        x with { Batch = 1, Tokens = tokens, Offset = x.Offset + b * x.BatchStride + firstToken * x.TokenStride };

    private static unsafe void Compute(in AttentionCall call, AttentionOperand q, AttentionOperand k, AttentionOperand v,
        AttentionOperand o, int dqk, int dv, int group, int kvLen, in AttentionMask mask, BiasView bias, float* sinks, float* slopes,
        float softcap, double[] scores, double[] acc, Span<float> lse)
    {
        for (int b = 0; b < call.Batch; b++)
            for (int h = 0; h < call.Heads; h++)
            {
                int hk = h / group;
                for (int r = 0; r < call.QueryTokens; r++)
                {
                    int qpos = call.Positions.QueryOffset + r;
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < kvLen; j++)
                    {
                        if (!Visible(in mask, qpos, j)) { scores[j] = double.NegativeInfinity; continue; }
                        double dot = 0;
                        for (int c = 0; c < dqk; c++) dot += Read(in q, b, h, r, c) * Read(in k, b, hk, j, c);
                        double s = call.Scale * dot;
                        if (softcap > 0f) s = softcap * Math.Tanh(s / softcap);
                        s += bias.At(b, h, r, j);
                        if (slopes != null) s += slopes[h] * (mask.Causal ? j - qpos : -Math.Abs(j - qpos));
                        scores[j] = s;
                        if (s > max || double.IsNaN(s)) max = s;
                    }
                    double sink = sinks == null ? double.NegativeInfinity : sinks[h];
                    double m = Math.Max(max, sink);
                    Array.Clear(acc, 0, dv);
                    double sum = double.IsNegativeInfinity(sink) ? 0 : Math.Exp(sink - m);
                    if (!double.IsNegativeInfinity(max))
                        for (int j = 0; j < kvLen; j++)
                        {
                            if (double.IsNegativeInfinity(scores[j])) continue;
                            double p = Math.Exp(scores[j] - m);
                            sum += p;
                            for (int c = 0; c < dv; c++) acc[c] += p * Read(in v, b, hk, j, c);
                        }
                    // A fully excluded row with no sink writes zeros; a NaN anywhere in the row stays NaN (contract §3).
                    double inv = sum > 0 ? 1.0 / sum : double.IsNaN(sum) ? double.NaN : 0.0;
                    for (int c = 0; c < dv; c++) Write(in o, b, h, r, c, (float)(acc[c] * inv));
                    if (!lse.IsEmpty)
                        lse[(b * call.Heads + h) * call.QueryTokens + r] =
                            sum > 0 ? (float)(m + Math.Log(sum)) : double.IsNaN(sum) ? float.NaN : float.NegativeInfinity;
                }
            }
    }

    private static bool Visible(in AttentionMask m, int qpos, int kpos)
    {
        int qi = m.BlockSize > 0 ? qpos / m.BlockSize : qpos, ki = m.BlockSize > 0 ? kpos / m.BlockSize : kpos;
        if (m.Causal && ki > qi) return false;
        if (m.WindowLeft is { } left && ki < qi - left) return false;
        if (m.WindowRight is { } right && ki > qi + right) return false;
        return true;
    }

    private static unsafe double Read(in AttentionOperand x, int b, int h, int t, int c)
    {
        long i = x.Offset + b * x.BatchStride + h * x.HeadStride + t * x.TokenStride + c;
        void* p = x.Storage.DataPointer;
        DType dt = x.Storage.DType;
        if (dt == DType.F32) return ((float*)p)[i];
        if (dt == DType.F16) return (double)BitConverter.UInt16BitsToHalf(((ushort*)p)[i]);
        if (dt == DType.BF16) return BitConverter.UInt32BitsToSingle((uint)((ushort*)p)[i] << 16);
        throw new AttentionUnsupportedException($"The host reference reads F32, F16 and BF16 operands, not {dt}.");
    }

    internal static unsafe void Write(in AttentionOperand x, int b, int h, int t, int c, float value)
    {
        long i = x.Offset + b * x.BatchStride + h * x.HeadStride + t * x.TokenStride + c;
        void* p = x.Storage.DataPointer;
        DType dt = x.Storage.DType;
        if (dt == DType.F32) ((float*)p)[i] = value;
        else if (dt == DType.F16) ((ushort*)p)[i] = BitConverter.HalfToUInt16Bits((Half)value);
        else if (dt == DType.BF16) ((ushort*)p)[i] = BFloat16Bits.FromFloat(value);
        else throw new AttentionUnsupportedException($"The host reference writes F32, F16 and BF16 outputs, not {dt}.");
    }

    /// <summary>An F32 bias of rank 2–4 read as <c>[B, H, Sq, Skv]</c>, axes of extent 1 broadcast.</summary>
    private readonly unsafe struct BiasView
    {
        private readonly float* _p;
        private readonly long _sb, _sh, _sq, _sk;

        private BiasView(float* p, long sb, long sh, long sq, long sk) { _p = p; _sb = sb; _sh = sh; _sq = sq; _sk = sk; }

        public static BiasView Of(Tensor? bias, in AttentionCall call)
        {
            if (bias is null) return default;
            if (bias.DType != DType.F32) throw new AttentionUnsupportedException("The host reference reads an F32 bias only.");
            TensorShape s = bias.Shape;
            int rank = s.Rank;
            long skv = s[rank - 1];
            long dq = s[rank - 2];
            long dh = rank >= 3 ? s[rank - 3] : 1;
            long db = rank >= 4 ? s[rank - 4] : 1;
            long sk = skv == 1 ? 0 : 1;
            long sq = dq == 1 ? 0 : skv;
            long sh = dh == 1 ? 0 : dq * skv;
            long sb = db == 1 ? 0 : dh * dq * skv;
            return new BiasView((float*)bias.DataPointer, sb, sh, sq, sk);
        }

        public double At(int b, int h, int r, int j) => _p == null ? 0.0 : _p[b * _sb + h * _sh + r * _sq + j * _sk];
    }
}
