using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Attention;

/// <summary>The legacy entry point a call came through. A pinned call is planned over that entry's rows only, so a
/// migrated call keeps the kernel it had until its own bounded A/B moves it.</summary>
public enum AttentionRoute
{
    /// <summary>The planner chooses among every row.</summary>
    Auto,

    /// <summary><c>ScaledDotProductAttention</c>, head-major.</summary>
    Dense,

    /// <summary><c>ScaledDotProductAttentionTokenMajor</c>, equal heads.</summary>
    TokenMajor,

    /// <summary><c>ScaledDotProductAttentionTokenMajor</c> with fewer K/V heads.</summary>
    TokenMajorGqa,

    /// <summary><c>FlashAttention</c>, host positions.</summary>
    Flash,

    /// <summary><c>FlashAttentionDev</c>, device positions.</summary>
    FlashDevice,
}

/// <summary>One attention launch (docs/ATTENTION_CONTRACT.md): operands, mask, positions, logit terms and permissions.</summary>
public readonly record struct AttentionCall
{
    /// <summary>Queries.</summary>
    public required AttentionOperand Query { get; init; }

    /// <summary>Keys; for a cache view, <see cref="AttentionOperand.Tokens"/> is the capacity.</summary>
    public required AttentionOperand Key { get; init; }

    /// <summary>Values.</summary>
    public required AttentionOperand Value { get; init; }

    /// <summary>Output; must not alias an input.</summary>
    public required AttentionOperand Output { get; init; }

    /// <summary>Score multiplier α; padding a head dim never changes it.</summary>
    public required float Scale { get; init; }

    /// <summary>Exclusions and additive terms.</summary>
    public AttentionMask Mask { get; init; }

    /// <summary>Valid key length and query position.</summary>
    public AttentionPositions Positions { get; init; }

    /// <summary>Soft-cap, sinks, ALiBi.</summary>
    public AttentionLogitTerms Logits { get; init; }

    /// <summary>Permitted approximations and their bounds.</summary>
    public AttentionNumerics Numerics { get; init; }

    /// <summary>The legacy entry point the call is pinned to; <see cref="AttentionRoute.Auto"/> plans freely.</summary>
    public AttentionRoute Route { get; init; }

    /// <summary>Set when the keys and values are paged: <see cref="Key"/> and <see cref="Value"/> are then a layer's page
    /// buffers and a row is found through this table. Null for contiguous keys and values. Only a row that declares
    /// <see cref="AttentionKernelCapability.PagedKv"/> reads such a call; every other row would take the page buffers for a
    /// contiguous cache.</summary>
    public AttentionKvPages? KvPages { get; init; }

    /// <summary>Set when each sequence of the batch has its own valid key length (docs/ATTENTION_CONTRACT.md §2): sequence
    /// <c>b</c> attends the first <c>SequenceLengths[b]</c> rows of its keys, clamped to the rows present, and under a causal
    /// mask its query rows are its last ones. <see cref="Positions"/> is then left unset. Null for one length shared by the
    /// batch. Only a row that declares <see cref="AttentionKernelCapability.SequenceLengths"/> reads such a call.</summary>
    public int[]? SequenceLengths { get; init; }

    /// <summary>With <see cref="SequenceLengths"/>, the same lengths as an I32 <c>[B]</c> tensor on the device, which the kernels read
    /// instead of an upload of the host values: a captured decode step reads whatever its owner wrote there before the replay. The host
    /// values then only bound the work (the split geometry), so each must be at least its device value. Only a row that declares
    /// <see cref="AttentionKernelCapability.DeviceSequenceLengths"/> reads such a call (CUDA's one-row-per-sequence decode).</summary>
    public Tensor? DeviceSequenceLengths { get; init; }

    /// <summary>When set, receives every row's natural-log LSE (§3) as F32 <c>[B, Hq, Sq]</c>. Only a row that declares
    /// <see cref="AttentionKernelCapability.Lse"/> writes it.</summary>
    public Tensor? Lse { get; init; }

    /// <summary>When set, only the row whose <see cref="AttentionKernelCapability.Id"/> this is may serve the call; the planner passes over
    /// every other row as if it did not cover the call. A caller that prepared its operands for one row (a cache stored in the dtype that
    /// row casts to) pins it, so a row it did not prepare for never takes the call silently: the call fails and the caller falls back.
    /// A pinned call takes no legacy entry.</summary>
    public string? PinnedRowId { get; init; }

    /// <summary>True for a call no legacy entry point carries: it has a length per sequence or an LSE output, and is pinned
    /// to the flash route, which is how <see cref="FromDecodeWithLengths"/> builds one. A GPU backend plans its flash rows
    /// directly for such a call, where only a row that declares what the call uses covers it.</summary>
    public bool PlansFlashRowsDirectly => (SequenceLengths is not null || Lse is not null) && Route == AttentionRoute.Flash;

    /// <summary>Batch.</summary>
    public int Batch => Query.Batch;

    /// <summary>Query heads.</summary>
    public int Heads => Query.Heads;

    /// <summary>Key/value heads.</summary>
    public int KvHeads => Key.Heads;

    /// <summary>Query heads per key/value head.</summary>
    public int KvGroup => Key.Heads == 0 ? 0 : Query.Heads / Key.Heads;

    /// <summary>Query rows present.</summary>
    public int QueryTokens => Query.Tokens;

    /// <summary>Key rows present (a cache's capacity).</summary>
    public int KeyTokens => Key.Tokens;

    /// <summary>Head dim of Q and K.</summary>
    public int QkHeadDim => Query.HeadDim;

    /// <summary>Head dim of V and the output.</summary>
    public int ValueHeadDim => Value.HeadDim;

    /// <summary>Keys actually attended.</summary>
    public int ValidKvLength => Positions.Bounded ? Positions.KvLength : Key.Tokens;

    /// <summary>What the legacy entry point for <see cref="Route"/> cannot carry, or null when it can carry the whole call.
    /// A backend that serves <see cref="IBackend.Attention"/> by re-entering that entry point refuses the rest rather than
    /// dropping it.</summary>
    public string? LegacyGap() => Gap(operands: true);

    /// <summary>What a row of the pinned route cannot carry once the operand views are set aside: the mask terms, logit terms
    /// and positions of a legacy entry. A backend whose rows take strided views plans over its rows when this is null.</summary>
    public string? TermsGap() => Gap(operands: false);

    private string? Gap(bool operands)
    {
        if (KvPages is not null) return "paged keys and values";
        if (SequenceLengths is not null) return "per-sequence key lengths";
        if (Lse is not null) return "an LSE output";
        AttentionMask m = Mask;
        AttentionLayout layout = Route is AttentionRoute.TokenMajor or AttentionRoute.TokenMajorGqa
            ? AttentionLayout.TokenMajor : AttentionLayout.HeadMajor;
        if (operands)
        {
            if (Query.Layout != layout || Key.Layout != layout || Value.Layout != layout || Output.Layout != layout)
                return $"{Query.Layout} operands on the {Route} route";
            if (!Query.IsPlain || !Key.IsPlain || !Value.IsPlain || !Output.IsPlain) return "strided operands";
            if (PinnedRowId is not null) return "a pinned row";
        }
        if (m.WindowRight is not null || m.BlockSize > 0) return "a right window or a block-causal mask";
        switch (Route)
        {
            case AttentionRoute.Dense or AttentionRoute.TokenMajor or AttentionRoute.TokenMajorGqa:
                if (operands && layout == AttentionLayout.TokenMajor && Batch > 1)
                    return "a batch above 1 (the token-major entry reads one sequence)";
                if (m.Causal || m.WindowLeft is not null) return "a causal or windowed mask (it takes an additive bias)";
                if (Logits.Any) return "a softcap, sinks or ALiBi";
                if (Positions.OnDevice || (Positions.Bounded && (Positions.KvLength != Key.Tokens || Positions.QueryOffset != 0)))
                    return "key or query positions";
                return null;
            case AttentionRoute.Flash:
                if (m.Bias is not null) return "an additive bias";
                return Positions.OnDevice ? "device positions (the FlashDevice route reads them)" : null;
            case AttentionRoute.FlashDevice:
                if (m.Bias is not null) return "an additive bias";
                return Logits.Sinks is not null || Logits.AlibiSlopes is not null ? "sinks or ALiBi" : null;
            default:
                return "an unpinned route";
        }
    }

    /// <summary>A <c>ScaledDotProductAttention</c> call: head-major operands, an optional additive bias.</summary>
    public static AttentionCall FromScaledDotProductAttention(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask,
        float scale, bool allowF16) => new()
        {
            Query = AttentionOperand.HeadMajor(query), Key = AttentionOperand.HeadMajor(key),
            Value = AttentionOperand.HeadMajor(value), Output = AttentionOperand.HeadMajor(output),
            Scale = scale, Mask = AttentionMask.Additive(mask), Numerics = AttentionNumerics.FromLegacy(allowF16),
            Route = AttentionRoute.Dense,
        };

    /// <summary>A <c>ScaledDotProductAttentionTokenMajor</c> call; <paramref name="kvHeads"/> below
    /// <paramref name="heads"/> is the grouped-query overload.</summary>
    public static AttentionCall FromTokenMajor(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask, int heads,
        int kvHeads, int headDim, float scale, bool allowF16)
    {
        ValidateHeads(heads, kvHeads, headDim);
        return Token(AttentionOperand.TokenMajor(output, heads, headDim), AttentionOperand.TokenMajor(query, heads, headDim),
            AttentionOperand.TokenMajor(key, kvHeads, headDim), AttentionOperand.TokenMajor(value, kvHeads, headDim), mask, heads, kvHeads,
            scale, allowF16);
    }

    /// <summary>A token-major call over <paramref name="batch"/> sequences whatever each tensor's rank: <c>[B, S, heads·D]</c> rows
    /// read as B sequences rather than one of B·S tokens.</summary>
    public static AttentionCall FromTokenMajor(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask, int heads,
        int kvHeads, int headDim, float scale, bool allowF16, int batch)
    {
        ValidateHeads(heads, kvHeads, headDim);
        return Token(AttentionOperand.TokenMajor(output, heads, headDim, batch), AttentionOperand.TokenMajor(query, heads, headDim, batch),
            AttentionOperand.TokenMajor(key, kvHeads, headDim, batch), AttentionOperand.TokenMajor(value, kvHeads, headDim, batch), mask,
            heads, kvHeads, scale, allowF16);
    }

    private static void ValidateHeads(int heads, int kvHeads, int headDim)
    {
        if (heads <= 0 || kvHeads <= 0 || headDim <= 0)
            throw new ArgumentException($"Token-major attention needs positive heads, kvHeads and headDim; got {heads}, {kvHeads}, {headDim}.");
    }

    private static AttentionCall Token(AttentionOperand output, AttentionOperand query, AttentionOperand key, AttentionOperand value,
        Tensor? mask, int heads, int kvHeads, float scale, bool allowF16) => new()
        {
            Query = query, Key = key, Value = value, Output = output,
            Scale = scale, Mask = AttentionMask.Additive(mask), Numerics = AttentionNumerics.FromLegacy(allowF16),
            Route = kvHeads == heads ? AttentionRoute.TokenMajor : AttentionRoute.TokenMajorGqa,
        };

    /// <summary>Checks a legacy <c>kvGroup</c> against the operands it describes: the call derives <see cref="KvGroup"/> as
    /// <c>Hq / Hkv</c>, so the raw value a caller passes must agree with the shapes (0 and below read as 1). Returns the group.</summary>
    /// <exception cref="ArgumentException">The operands are not rank-4 head-major tensors with <c>Hq = kvGroup × Hkv</c>.</exception>
    public static int ValidateFlashGroup(Tensor query, Tensor key, int kvGroup)
    {
        int group = kvGroup <= 0 ? 1 : kvGroup;
        if (query.Shape.Rank != 4 || key.Shape.Rank != 4 || key.Shape[1] <= 0 || query.Shape[1] != (long)group * key.Shape[1])
            throw new ArgumentException(
                $"FlashAttention needs [B,Hq,S,D] operands with Hq = kvGroup × Hkv; got Q={query.Shape}, K={key.Shape}, kvGroup={kvGroup}.");
        return group;
    }

    /// <summary>A <c>FlashAttention</c> call: head-major Q/O, a head-major K/V cache whose first <paramref name="kvLen"/>
    /// rows are valid, query row 0 at <paramref name="qOffset"/>.</summary>
    public static AttentionCall FromFlashAttention(Tensor output, Tensor query, Tensor key, Tensor value, int kvLen, bool causal,
        int qOffset, float scale, float softcap, Tensor? sink, int slidingWindow, Tensor? alibiSlopes) => new()
        {
            Query = AttentionOperand.HeadMajor(query), Key = AttentionOperand.HeadMajor(key),
            Value = AttentionOperand.HeadMajor(value), Output = AttentionOperand.HeadMajor(output),
            Scale = scale, Mask = AttentionMask.FromFlash(causal, slidingWindow), Positions = AttentionPositions.Host(kvLen, qOffset),
            Logits = new(softcap, sink, alibiSlopes), Route = AttentionRoute.Flash,
        };

    /// <summary>A <see cref="FromFlashAttention"/> call whose keys and values are paged: <paramref name="keyPages"/> and
    /// <paramref name="valuePages"/> are one layer's page buffers, and the first <paramref name="kvLen"/> rows of the sequence
    /// are found through <paramref name="pages"/>.</summary>
    public static AttentionCall FromPagedFlashAttention(Tensor output, Tensor query, Tensor keyPages, Tensor valuePages,
        AttentionKvPages pages, int kvLen, bool causal, int qOffset, float scale, float softcap, Tensor? sink, int slidingWindow,
        Tensor? alibiSlopes) =>
        FromFlashAttention(output, query, keyPages, valuePages, kvLen, causal, qOffset, scale, softcap, sink, slidingWindow, alibiSlopes)
            with { KvPages = pages };

    /// <summary>A decode over a cache whose sequences have their own lengths (<see cref="SequenceLengths"/>): head-major Q
    /// <c>[B, Hq, S, D]</c>, cache K and V <c>[B, Hkv, capacity, D]</c>, the output <c>[B, S, Hq × D]</c>, and each row's
    /// LSE in <paramref name="lse"/> when one is given. The lengths are copied, so the call keeps the ones it was built with.</summary>
    /// <exception cref="ArgumentException">The operands are not of those ranks, or the output does not hold whole rows.</exception>
    public static AttentionCall FromDecodeWithLengths(Tensor output, Tensor query, Tensor key, Tensor value, int[] lengths, bool causal,
        float scale, Tensor? lse = null)
    {
        if (query.Shape.Rank != 4 || key.Shape.Rank != 4 || value.Shape.Rank != 4)
            throw new ArgumentException($"A decode takes Q [B, H, S, D] and K, V [B, Hkv, capacity, D]; got Q={query.Shape}, K={key.Shape}, V={value.Shape}.");
        return new()
        {
            Query = AttentionOperand.HeadMajor(query), Key = AttentionOperand.HeadMajor(key), Value = AttentionOperand.HeadMajor(value),
            Output = AttentionOperand.TokenMajor(output, (int)query.Shape[1], (int)value.Shape[3], (int)query.Shape[0]),
            Scale = scale, Mask = AttentionMask.FromFlash(causal, 0), SequenceLengths = (int[])lengths.Clone(), Lse = lse,
            Route = AttentionRoute.Flash,
        };
    }

    /// <summary>A <see cref="FromDecodeWithLengths"/> call whose <c>B</c> sequences share one layer's page buffers
    /// <paramref name="keyPages"/> and <paramref name="valuePages"/> (<c>[1, Hkv, pages × size, D]</c>): sequence <c>b</c> reads its
    /// rows through line <c>b</c> of <paramref name="pages"/>' table, <c>[B, pages per sequence]</c>.</summary>
    public static AttentionCall FromPagedDecodeWithLengths(Tensor output, Tensor query, Tensor keyPages, Tensor valuePages, AttentionKvPages pages,
        int[] lengths, bool causal, float scale, Tensor? lse = null) =>
        FromDecodeWithLengths(output, query, keyPages, valuePages, lengths, causal, scale, lse) with { KvPages = pages };

    /// <summary>A <c>FlashAttentionDev</c> call: as <see cref="FromFlashAttention"/>, positions read from
    /// <paramref name="devicePos"/> (the host values are the eager fallback's).</summary>
    public static AttentionCall FromFlashAttentionDev(Tensor output, Tensor query, Tensor key, Tensor value, int kvLen, bool causal,
        int qOffset, float scale, ulong devicePos, float softcap, int slidingWindow) => new()
        {
            Query = AttentionOperand.HeadMajor(query), Key = AttentionOperand.HeadMajor(key),
            Value = AttentionOperand.HeadMajor(value), Output = AttentionOperand.HeadMajor(output),
            Scale = scale, Mask = AttentionMask.FromFlash(causal, slidingWindow),
            Positions = AttentionPositions.Device(devicePos, kvLen, qOffset), Logits = new(softcap, null, null),
            Route = AttentionRoute.FlashDevice,
        };
}

/// <summary>No kernel row covers a call within its permissions and budget; the message names what was unmet.</summary>
public sealed class AttentionUnsupportedException(string message) : NotSupportedException(message);
