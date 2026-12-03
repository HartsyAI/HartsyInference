using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

// The prefix rewrite (IKvPrefixRewrite): keys and values a cache keeps in buffers of its own, read in place as a leading run of
// rows, and the dtype such a cache stores them in.
public sealed partial class AttentionLayer
{
    // The backend whose rows refused the in-place prefix call; later calls on it copy the rows without asking again.
    private IBackend? _prefixViewRefusedBy;

    /// <summary>The dtype the token-major call of this layer reads its keys and values in on <paramref name="backend"/> when they
    /// arrive in <paramref name="act"/>: F16 when the row the backend plans for an F32 call of <paramref name="tokens"/> rows casts
    /// its operands to F16 with saturation (cuDNN's cast row on CUDA), else <paramref name="act"/>. A cache that keeps keys and
    /// values for this layer and stores them in this dtype moves that cast from every read to its one write, and the call reads the
    /// same values. CPU and Vulkan, whose F32 calls compute in F32, keep <paramref name="act"/>.</summary>
    public DType KvReadDType(IBackend backend, DType act, int tokens)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(tokens, 1);
        if (act != DType.F32 || !TokenMajorServed(backend, 1, tokens, tokens, act, default))
            return act;
        // Shape only: planning never touches the storage, which a new tensor allocates on first touch.
        TensorShape shape = new(tokens, (long)_config.Heads * _config.HeadDim);
        TensorShape kvShape = new(tokens, (long)_config.KvHeads * _config.HeadDim);
        using Tensor q = new(shape, act), output = new(shape, act), k = new(kvShape, act), v = new(kvShape, act);
        AttentionCall call = TokenMajorCall(output, q, k, v, 1, default);
        AttentionKernelCapability? row = backend.PlanAttention(in call).Row?.Capability;
        bool narrowsToF16 = row is not null && (row.Lowering & AttentionLowering.Cast) != 0 && row.Saturates
            && (row.QueryTypes & AttentionDTypes.F16) != 0 && (row.KvTypes & AttentionDTypes.F16) != 0;
        return narrowsToF16 ? DType.F16 : act;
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
    /// does with F32 operands. Null, with Q kept, when the layer is not on the token-major entry or the backend's rows do not read
    /// the view; Q is disposed otherwise.</summary>
    private Tensor? TryAttendPrefixInPlace(IBackend backend, Tensor q, in KvPrefix prefix, int sq, DType act, TensorShape outShape,
        in AttentionCallContext context)
    {
        DType kv = prefix.Keys.DType;
        if (ReferenceEquals(Volatile.Read(ref _prefixViewRefusedBy), backend) || !TokenMajorServed(backend, 1, sq, prefix.Tokens, act, in context)
            || (kv != act && !(act == DType.F32 && (kv == DType.F16 || kv == DType.BF16))) || q.DType != act)
            return null;
        Tensor? qx = null, ox = null;
        try
        {
            if (kv != act)
            {
                qx = new Tensor(q.Shape, kv);
                CastTo(backend, qx, q);
            }
            ox = new Tensor(outShape, kv);
            AttentionCall call = TokenMajorCall(ox, qx ?? q, prefix.Keys, prefix.Values, 1, in context) with
            {
                Key = AttentionOperand.LeadingRows(prefix.Keys, prefix.Tokens, _config.KvHeads, _config.HeadDim),
                Value = AttentionOperand.LeadingRows(prefix.Values, prefix.Tokens, _config.KvHeads, _config.HeadDim),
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

    /// <summary>The leading rows of the rewrite's buffers as fresh tensors in <paramref name="act"/>, for an entry or a backend that
    /// does not read them in place. Q is disposed when this throws.</summary>
    private (Tensor K, Tensor V) CopyPrefix(IBackend backend, Tensor q, in KvPrefix prefix, DType act)
    {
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
