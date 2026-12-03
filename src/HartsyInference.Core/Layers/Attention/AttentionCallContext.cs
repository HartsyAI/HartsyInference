using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

/// <summary>A rotation the transform stage applies from tables the caller supplies for this call.</summary>
public enum QkRotationKind
{
    /// <summary>No rotation.</summary>
    None,

    /// <summary>Interleaved pairs, one shared table over each tensor with its own head count (<c>RotaryCall.Rows</c>).</summary>
    InterleavedPairs,

    /// <summary>Rotate-half with tables broadcast over heads (<c>RotaryCall.TokenMajor</c>).</summary>
    RotateHalf,

    /// <summary>LTX-2's split rotation, fused with the full-width norm.</summary>
    FullWidthSplit,

    /// <summary>The LTX-0.9 lineage: interleaved pairs over the full inner width after the full-width norm.</summary>
    FullWidthInterleaved,

    /// <summary>Rotate-half on Q and K together: set on both, with one table pair.</summary>
    RotateHalfPaired,

    /// <summary>Interleaved pairs with per-head tables <c>[heads, S, D]</c> (<c>RotaryCall.RowsPerHead</c>).</summary>
    InterleavedPairsPerHead,
}

/// <summary>One tensor's rotation tables for this call; <paramref name="Tokens"/> is the row count the tables cover.</summary>
public readonly record struct QkRotation(QkRotationKind Kind, Tensor? Cos, Tensor? Sin, int Tokens = 0)
{
    /// <summary>No rotation.</summary>
    public static QkRotation None => default;
}

/// <summary>Rotates token-major Q and K on the device before the head permute; a model's RoPE implements it.</summary>
/// <remarks>Device ops only, so it is capture-safe; the implementation leases its own tables around the call.</remarks>
public interface IQkRotation
{
    /// <summary>Rotates <c>[B, S, heads, D]</c> <paramref name="q"/> and <c>[B, S, kvHeads, D]</c> <paramref name="k"/> in place.</summary>
    void RotateTokenMajor(IBackend backend, Tensor q, Tensor k, int heads, int kvHeads);
}

/// <summary>Rotates head-major Q and K after the permute: the batched fallback of a model whose device rotation is single
/// batch item. Host math: it synchronizes and is never on a captured path.</summary>
public interface IHeadMajorQkRotation
{
    /// <summary>Rotates <c>[B, heads, S, D]</c> <paramref name="q"/> and <c>[B, kvHeads, S, D]</c> <paramref name="k"/> in place.</summary>
    void RotateHeadMajor(IBackend backend, Tensor q, Tensor k, int batch, int heads, int kvHeads, int tokens);
}

/// <summary>Replaces the rotated K and V before the head permute (a context-parallel exchange, a cached prefix, appended
/// references).</summary>
public interface IKvRewrite
{
    /// <summary>The K and V to attend over, <c>[B, Skv', kvHeads·D]</c> or <c>[B, Skv', kvHeads, D]</c> of any length; it takes
    /// over <paramref name="k"/> and <paramref name="v"/>, also when it throws (another rank may still be reading them). A
    /// context bias must already span the rewritten keys.</summary>
    (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v);
}

/// <summary>Keys and values a rewrite keeps in buffers of its own, token-major <c>[rows, kvHeads·D]</c>: the attention reads the
/// first <paramref name="Tokens"/> rows of each. Both buffers are borrowed for the call. <paramref name="NextTokens"/> is the prefix the
/// rewrite expects the layer's next pass to read from the same buffers (0: none known), so the layer can have the backend prepare that
/// call while this one runs (<see cref="IBackend.PrepareAttention"/>).</summary>
public readonly record struct KvPrefix(Tensor Keys, Tensor Values, int Tokens, int NextTokens = 0);

/// <summary>A rewrite that writes the call's K and V into buffers it owns and has the attention read a leading run of their rows in
/// place, so the history is not copied for every call. The buffers may hold a narrower dtype than the call computes in (the one the
/// backend would cast the call's operands to anyway); the layer then casts Q to it and the output back. A backend that does not
/// read such a view gets a copy of the rows in the call's dtype instead, with the same result.</summary>
public interface IKvPrefixRewrite : IKvRewrite
{
    /// <summary>Takes over <paramref name="k"/> and <paramref name="v"/> (<c>[S, kvHeads·D]</c>, also when it throws), stores them,
    /// and returns the buffers and the rows to attend over, the stored ones included.</summary>
    KvPrefix Append(IBackend backend, Tensor k, Tensor v);
}

/// <summary>Receives the rotated K and V a call attends over; the receiver owns them once the call returns, and a call that
/// throws after the capture disposes them.</summary>
public interface IKvCapture
{
    /// <summary>Takes <paramref name="k"/> and <paramref name="v"/>; the layer reads but no longer disposes them.</summary>
    void Capture(Tensor k, Tensor v);
}

/// <summary>Keeps the captured K and V for the caller, who disposes them (they are null if the call failed before its
/// attention).</summary>
public sealed class CapturedKv : IKvCapture
{
    /// <summary>The captured K.</summary>
    public Tensor? Key { get; private set; }

    /// <summary>The captured V.</summary>
    public Tensor? Value { get; private set; }

    /// <inheritdoc/>
    public void Capture(Tensor k, Tensor v) => (Key, Value) = (k, v);
}

/// <summary>Head-major key and value projections of a constant key/value input, kept across calls by the caller's cache. The
/// cache owns what it stores; a hit is borrowed.</summary>
public interface ICachedKv
{
    /// <summary>The cached <c>[B, heads, Skv, D]</c> key and value of <paramref name="kvInput"/> on <paramref name="backend"/>;
    /// the caller must not dispose them.</summary>
    bool TryGet(IBackend backend, Tensor kvInput, out Tensor keyMh, out Tensor valueMh);

    /// <summary>Offers the projected head-major key and value; true when the cache took ownership of both.</summary>
    bool TryStore(IBackend backend, Tensor kvInput, Tensor keyMh, Tensor valueMh);
}

/// <summary>Observes the normed Q, K and V of a call before any rotation, and keeps none of them: it copies what it needs.</summary>
public interface IQkvTap
{
    /// <summary>Called once per call after the QK norm and before the rotation, with token-major <paramref name="q"/>,
    /// <paramref name="k"/> and <paramref name="v"/>; the layer still owns all three.</summary>
    void Observe(IBackend backend, Tensor q, Tensor k, Tensor v);
}

/// <summary>Reads named intermediates of a call for diagnostics. It must not keep or modify them, and is never set on a
/// captured path.</summary>
public interface IAttentionProbe
{
    /// <summary>Called with each intermediate as it is produced: <c>q</c>, <c>k</c>, <c>v</c>, <c>qNormed</c>, <c>kNormed</c>
    /// and <c>attention</c> (the output, head-major or in the token-major entry's rows).</summary>
    void Observe(string point, Tensor value);
}

/// <summary>The per-call inputs of an attention layer. Every member is borrowed for the call.</summary>
public readonly record struct AttentionCallContext
{
    /// <summary>Table rotation of Q.</summary>
    public QkRotation QueryRotation { get; init; }

    /// <summary>Table rotation of K.</summary>
    public QkRotation KeyRotation { get; init; }

    /// <summary>A model rotation of Q and K together, used instead of the tables.</summary>
    public IQkRotation? Rotation { get; init; }

    /// <summary>A host rotation after the head permute; forces the head-major entry.</summary>
    public IHeadMajorQkRotation? HeadMajorRotation { get; init; }

    /// <summary>F32 additive bias broadcast over the scores.</summary>
    public Tensor? Bias { get; init; }

    /// <summary>A scale multiplied into V right after its projection, with V's shape and dtype (Krea 2's token weights).</summary>
    public Tensor? ValueRowScale { get; init; }

    /// <summary>Diagnostics; null in production.</summary>
    public IAttentionProbe? Probe { get; init; }

    /// <summary>Replaces the rotated K and V before the head permute.</summary>
    public IKvRewrite? KvRewrite { get; init; }

    /// <summary>Keeps the rotated K and V (after any rewrite) for the caller.</summary>
    public IKvCapture? KvCapture { get; init; }

    /// <summary>Observes Q, K and V after the QK norm and before the rotation.</summary>
    public IQkvTap? Tap { get; init; }

    /// <summary>Constant head-major key and value for <see cref="AttentionLayer.AttendBranchHeadMajor"/>.</summary>
    public ICachedKv? CachedKv { get; init; }

    /// <summary>The layer disposes the query input, and a distinct key/value input, once the projections have read them; a
    /// failure after that point leaves nothing for the caller to dispose.</summary>
    public bool ReleaseInputs { get; init; }

    /// <summary>A cross-attention disposes its query input right after the Q projection, before K and V are allocated; the
    /// key/value input stays the caller's, and so does the query input if its projection throws.</summary>
    public bool ReleaseQueryAfterProjection { get; init; }
}
