using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

// The prefix rewrite (IKvPrefixRewrite): keys and values a cache keeps in buffers of its own, read in place as a leading run of
// rows, and the dtype such a cache stores them in.
public sealed partial class AttentionLayer
{
    // The backend whose rows refused the in-place prefix call; later calls on it copy the rows without asking again.
    private IBackend? _prefixViewRefusedBy;

    // The prefix calls over narrowed buffers that fell back to the copy; the first one is warned about.
    private int _narrowFallbacks;

    // The cast row a narrowed cache was stored for, per backend: the only row its prefix calls may run on.
    private (IBackend? Backend, string? RowId) _castRow;

    // The next prefix length this layer last asked a backend to prepare, so each length is asked for once.
    private (IBackend? Backend, int Tokens) _prepared;

    /// <summary>The prefix calls over narrowed buffers that did not run on the cast row and fell back to the widened copy.</summary>
    internal int NarrowFallbacks => Volatile.Read(ref _narrowFallbacks);

    /// <summary>The dtype a cache of this layer's keys and values should store them in on <paramref name="backend"/> when they arrive
    /// in <paramref name="act"/>, for calls of <paramref name="queryTokens"/> query rows over <paramref name="queryTokens"/> up to
    /// <paramref name="maxKeyTokens"/> keys: F16 when, at both lengths, the row the backend plans for the F32 call casts its operands to
    /// F16 with saturation (cuDNN's cast row on CUDA) and the same row takes the F16 call over a leading-rows view in place. Else
    /// <paramref name="act"/>. Under F16 the cast moves from every read to the one write, and the row reads the values it read before.
    /// Only the two ends are planned: a row's limits (head dim, key count, workspace) are monotone in the key length, so a row that takes
    /// the shortest and the longest prefix takes every one between; no row today admits a band of lengths. A row's health and refusals
    /// can change at run time; the prefix call is pinned to that row, and a call it then does not serve attends over the F16 keys and
    /// values widened to <paramref name="act"/>, a rounding change the layer logs (see <see cref="TryAttendPrefixInPlace"/>). CPU and
    /// Vulkan rows that compute F32 in F32 keep <paramref name="act"/>.</summary>
    public DType KvReadDType(IBackend backend, DType act, int queryTokens, int maxKeyTokens)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(queryTokens, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxKeyTokens, queryTokens);
        if (act != DType.F32)
            return act;
        foreach (int keys in (ReadOnlySpan<int>)[queryTokens, maxKeyTokens])
        {
            if (!TokenMajorServed(backend, 1, queryTokens, keys, act, default) || !CastRowServesView(backend, act, queryTokens, keys, maxKeyTokens))
                return act;
        }
        return DType.F16;
    }

    /// <summary>Whether a prefix rewrite's buffers of <paramref name="kv"/> and <paramref name="maxKeyTokens"/> rows are read in place by calls of
    /// <paramref name="queryTokens"/> query rows in <paramref name="act"/>, at the shortest and the longest prefix: the token-major entry serves
    /// them and the backend plans a row for the leading-rows view (the cast row for narrower buffers, as <see cref="KvReadDType"/> chose).
    /// False means each call attends over a copy of the rows in <paramref name="act"/> (<see cref="CopyPrefix"/>). Planning only.</summary>
    public bool ReadsPrefixInPlace(IBackend backend, DType act, DType kv, int queryTokens, int maxKeyTokens)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(queryTokens, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxKeyTokens, queryTokens);
        if (kv != act)
            return act == DType.F32 && kv == DType.F16 && KvReadDType(backend, act, queryTokens, maxKeyTokens) == kv;
        long qWidth = (long)_config.Heads * _config.HeadDim, kvWidth = (long)_config.KvHeads * _config.HeadDim;
        // Shape only, as in CastRowServesView: a new tensor allocates host memory on first touch, and planning never touches the storage.
        using Tensor q = new(new TensorShape(queryTokens, qWidth), act), output = new(new TensorShape(queryTokens, qWidth), act);
        using Tensor keysBuffer = new(new TensorShape(maxKeyTokens, kvWidth), kv), valuesBuffer = new(new TensorShape(maxKeyTokens, kvWidth), kv);
        foreach (int keys in (ReadOnlySpan<int>)[queryTokens, maxKeyTokens])
        {
            if (!TokenMajorServed(backend, 1, queryTokens, keys, act, default))
                return false;
            AttentionCall view = TokenMajorCall(output, q, keysBuffer, valuesBuffer, 1, default) with
            {
                Key = AttentionOperand.LeadingRows(keysBuffer, keys, _config.KvHeads, _config.HeadDim),
                Value = AttentionOperand.LeadingRows(valuesBuffer, keys, _config.KvHeads, _config.HeadDim),
            };
            if (backend.PlanAttention(in view).Row is null)
                return false;
        }
        return true;
    }

    /// <summary>Whether the F32 call of <paramref name="keys"/> keys plans to a saturating F16 cast row, and the F16 call over the leading
    /// rows of a <paramref name="bufferRows"/>-row buffer plans to that same row.</summary>
    private bool CastRowServesView(IBackend backend, DType act, int queryTokens, int keys, int bufferRows)
    {
        if (CastRowId(backend, act, queryTokens, keys) is not { } wide)
            return false;
        long qWidth = (long)_config.Heads * _config.HeadDim, kvWidth = (long)_config.KvHeads * _config.HeadDim;
        using Tensor q16 = new(new TensorShape(queryTokens, qWidth), DType.F16), output16 = new(new TensorShape(queryTokens, qWidth), DType.F16);
        using Tensor buffer = new(new TensorShape(bufferRows, kvWidth), DType.F16), buffer2 = new(new TensorShape(bufferRows, kvWidth), DType.F16);
        AttentionCall view = TokenMajorCall(output16, q16, buffer, buffer2, 1, default) with
        {
            Key = AttentionOperand.LeadingRows(buffer, keys, _config.KvHeads, _config.HeadDim),
            Value = AttentionOperand.LeadingRows(buffer2, keys, _config.KvHeads, _config.HeadDim),
        };
        return backend.PlanAttention(in view).Row?.Capability.Id == wide;
    }

    /// <summary>The id of the row the backend plans for the F32 call of <paramref name="keys"/> keys when that row casts the operands to F16
    /// with saturation; null for any other row.</summary>
    private string? CastRowId(IBackend backend, DType act, int queryTokens, int keys)
    {
        // Shape only: planning never touches the storage, which a new tensor allocates on first touch.
        long qWidth = (long)_config.Heads * _config.HeadDim, kvWidth = (long)_config.KvHeads * _config.HeadDim;
        using Tensor q = new(new TensorShape(queryTokens, qWidth), act), output = new(new TensorShape(queryTokens, qWidth), act);
        using Tensor k = new(new TensorShape(keys, kvWidth), act), v = new(new TensorShape(keys, kvWidth), act);
        AttentionKernelCapability? wide = backend.PlanAttention(TokenMajorCall(output, q, k, v, 1, default)).Row?.Capability;
        return wide is null || (wide.Lowering & AttentionLowering.Cast) == 0 || !wide.Saturates
            || (wide.QueryTypes & AttentionDTypes.F16) == 0 || (wide.KvTypes & AttentionDTypes.F16) == 0
            ? null : wide.Id;
    }

    /// <summary>Hands K and V to the prefix rewrite. A batch, a bias or a capture is refused, with Q, K and V disposed.</summary>
    private static KvPrefix AppendPrefix(IBackend backend, Tensor q, Tensor k, Tensor v, IKvPrefixRewrite rewrite, int batch,
        in AttentionCallContext context)
    {
        if (batch != 1 || context.Bias is not null || context.KvCapture is not null)
        {
            q.Dispose();
            k.Dispose();
            v.Dispose();
            throw new NotSupportedException("A prefix rewrite attends one sequence with no bias and no K/V capture.");
        }
        try
        {
            KvPrefix prefix = rewrite.Append(backend, k, v);
            if (prefix.Keys.DType != prefix.Values.DType || prefix.Keys.Shape != prefix.Values.Shape || prefix.Tokens < 1)
                throw new InvalidOperationException($"A prefix rewrite returned keys {prefix.Keys.Shape} {prefix.Keys.DType}, values "
                    + $"{prefix.Values.Shape} {prefix.Values.DType} and {prefix.Tokens} rows.");
            return prefix;
        }
        catch
        {
            q.Dispose();
            throw;
        }
    }

    /// <summary>The token-major call over the leading rows of the rewrite's buffers, read in place. Buffers narrower than the call
    /// (F16 or BF16 under an F32 call) are met by casting Q to their dtype and the output back, which is what the backend's cast row
    /// does with F32 operands; that call is pinned to the cast row (<see cref="AttentionCall.PinnedRowId"/>), so it runs there or not at
    /// all, never silently on another row. Null, with Q kept, when the layer is not on the token-major entry, the backend's rows do not
    /// read the view, or (narrowed buffers) the cast row does not serve the call; Q is disposed otherwise. A refusal by every row (an open
    /// cuDNN breaker leaves the pinned row unadmitted, which is one) sends this layer to the copy for the rest of the run; a decline, one call.</summary>
    private Tensor? TryAttendPrefixInPlace(IBackend backend, Tensor q, in KvPrefix prefix, int sq, DType act, TensorShape outShape,
        in AttentionCallContext context)
    {
        DType kv = prefix.Keys.DType;
        if (ReferenceEquals(Volatile.Read(ref _prefixViewRefusedBy), backend) || !TokenMajorServed(backend, 1, sq, prefix.Tokens, act, in context)
            || (kv != act && !(act == DType.F32 && (kv == DType.F16 || kv == DType.BF16))) || q.DType != act)
            return null;
        string? pin = null;
        if (kv != act)
        {
            (IBackend? Backend, string? RowId) cast = _castRow;
            if (!ReferenceEquals(cast.Backend, backend))
            {
                cast = (backend, CastRowId(backend, act, sq, prefix.Tokens));
                _castRow = cast;
            }
            if (cast.RowId is null)
                return null;
            pin = cast.RowId;
        }
        Tensor? qx = null, ox = null;
        AttentionCall call;
        try
        {
            if (kv != act)
            {
                qx = new Tensor(q.Shape, kv);
                CastTo(backend, qx, q);
            }
            ox = new Tensor(outShape, kv);
            call = TokenMajorCall(ox, qx ?? q, prefix.Keys, prefix.Values, 1, in context) with
            {
                Key = AttentionOperand.LeadingRows(prefix.Keys, prefix.Tokens, _config.KvHeads, _config.HeadDim),
                Value = AttentionOperand.LeadingRows(prefix.Values, prefix.Tokens, _config.KvHeads, _config.HeadDim),
                PinnedRowId = pin,
            };
            using (StageProfiler.Begin(backend, ProfilePrefix, ProfileSdpaTokenMajor))
                backend.Attention(in call);
        }
        catch (Exception error) when (error is AttentionUnsupportedException or AttentionRecoverableException)
        {
            // Nothing was written: the call falls back to a copy of the rows. A refusal by every row holds for the backend; a decline may not.
            if (error is AttentionUnsupportedException)
                Volatile.Write(ref _prefixViewRefusedBy, backend);
            qx?.Dispose();
            ox?.Dispose();
            return null;
        }
        catch
        {
            qx?.Dispose();
            ox?.Dispose();
            q.Dispose();
            throw;
        }
        PrepareNextPrefix(backend, in call, in prefix);
        qx?.Dispose();
        q.Dispose();
        if (kv == act)
        {
            context.Probe?.Observe("attention", ox);
            return ox;
        }
        Tensor flat = new(outShape, act);
        try
        {
            backend.CastToF32(flat, ox);
        }
        catch
        {
            flat.Dispose();
            throw;
        }
        finally
        {
            ox.Dispose();
        }
        context.Probe?.Observe("attention", flat);
        return flat;
    }

    /// <summary>Asks the backend to prepare the call this layer's next pass makes over the same buffers (<see cref="KvPrefix.NextTokens"/>
    /// rows), once per length: <paramref name="call"/> with only the key and value rows changed. Nothing runs, so the output is the one it
    /// would be without the hint.</summary>
    private void PrepareNextPrefix(IBackend backend, in AttentionCall call, in KvPrefix prefix)
    {
        int next = prefix.NextTokens;
        long row = (long)_config.KvHeads * _config.HeadDim;
        if (next <= 0 || next == prefix.Tokens || (long)next * row > prefix.Keys.ElementCount || _prepared == (backend, next))
            return;
        _prepared = (backend, next);
        backend.PrepareAttention(call with
        {
            Key = AttentionOperand.LeadingRows(prefix.Keys, next, _config.KvHeads, _config.HeadDim),
            Value = AttentionOperand.LeadingRows(prefix.Values, next, _config.KvHeads, _config.HeadDim),
        });
    }

    /// <summary>The leading rows of the rewrite's buffers as fresh tensors in <paramref name="act"/>, for an entry or a backend that
    /// does not read them in place. Q is disposed when this throws.</summary>
    private (Tensor K, Tensor V) CopyPrefix(IBackend backend, Tensor q, in KvPrefix prefix, DType act)
    {
        // Narrowed buffers reach here only when the cast row KvReadDType planned no longer serves the call (a cuDNN breaker, a refusal,
        // a decline): the keys and values, this frame's included, were rounded for that row, and the row that runs now would have read
        // them unrounded. Not silent.
        if (prefix.Keys.DType != act && Interlocked.Increment(ref _narrowFallbacks) == 1)
            Logs.Warning($"[Attention] A {prefix.Keys.DType} key/value cache was stored for a row that casts to it, but this {act} call "
                + $"({prefix.Tokens} keys) did not run on that row; it attends over the {prefix.Keys.DType}-rounded keys and values (the "
                + $"history and this call's own) widened to {act}, which differs in rounding from an uncached {act} call. Logged once per layer.");
        Tensor? keys = null;
        try
        {
            keys = CopyRows(backend, prefix.Keys, prefix.Tokens, act);
            return (keys, CopyRows(backend, prefix.Values, prefix.Tokens, act));
        }
        catch
        {
            keys?.Dispose();
            q.Dispose();
            throw;
        }
    }

    private static Tensor CopyRows(IBackend backend, Tensor buffer, int tokens, DType act)
    {
        TensorShape shape = new(tokens, buffer.Shape[1]);
        Tensor rows = new(shape, buffer.DType);
        try
        {
            StridedCopies.SliceAxis(backend, rows, buffer, axis: 0, start: 0, length: tokens);
            if (rows.DType == act)
                return rows;
            Tensor cast = new(shape, act);
            try
            {
                CastTo(backend, cast, rows);
            }
            catch
            {
                cast.Dispose();
                throw;
            }
            rows.Dispose();
            return cast;
        }
        catch
        {
            rows.Dispose();
            throw;
        }
    }

    /// <summary>A device cast between F32 and F16 or BF16, in either direction.</summary>
    private static void CastTo(IBackend backend, Tensor output, Tensor input)
    {
        DType to = output.DType, from = input.DType;
        if (to == DType.F16 && from == DType.F32)
            backend.CastToF16(output, input);
        else if (to == DType.BF16 && from == DType.F32)
            backend.CastToBf16(output, input);
        else if (to == DType.F32 && (from == DType.F16 || from == DType.BF16))
            backend.CastToF32(output, input);
        else
            throw new NotSupportedException($"The prefix path casts between F32 and F16 or BF16; got {from} to {to}.");
    }
}
