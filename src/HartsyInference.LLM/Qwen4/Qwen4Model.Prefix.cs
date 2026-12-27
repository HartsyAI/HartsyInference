using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>A copy of a sequence's state at one length, so the sequence can go back to it (<see cref="TryRollBack"/>): the Gated DeltaNet
    /// conv histories and recurrent states and the n-gram layers' windows, copied, and each attention layer's row count and indexer phase.
    /// The attention rows themselves are not copied: rows past the mark are rewritten by the next append.</summary>
    internal sealed class StateMark : IDisposable
    {
        internal required int Length { get; init; }
        internal required int PositionDelta { get; init; }
        internal required Tensor?[] Conv { get; init; }
        internal required Tensor?[] Recurrent { get; init; }
        internal required Qwen4Rows?[] Ple { get; init; }
        internal required bool[] IndexerLive { get; init; }

        public void Dispose()
        {
            foreach (Tensor? t in Conv) t?.Dispose();
            foreach (Tensor? t in Recurrent) t?.Dispose();
        }
    }

    /// <summary>State marks a sequence keeps for its follow-up turns (<c>Qwen4SsmModel</c>): the ends of its latest prompts.</summary>
    public const int MarksKept = 4;

    /// <summary>The active Gated DeltaNet state, the retained conversation marks and one temporary copy. A prefill retry mark
    /// and the replacement conversation mark (taken before retiring the oldest) occupy that last slot at different times.</summary>
    public const int DeviceStateCopies = MarksKept + 2;

    /// <summary>Peak device bytes for Gated DeltaNet histories and recurrent states in [<paramref name="start"/>, <paramref name="end"/>).</summary>
    internal long RecurrentReserveBytes(int start, int end)
    {
        int linear = 0;
        for (int i = start; i < end; i++)
            if (_cfg.IsLinear(i)) linear++;
        return checked((long)DeviceStateCopies * linear * _cfg.DeltaNetStateBytes());
    }

    /// <summary>Test hook: the device room every stage reports to <see cref="TryGrowState"/>, in bytes, the CPU included; null reads the
    /// device.</summary>
    internal long? GrowRoomForTest { get; set; }

    /// <summary>Test hook: with <see cref="GrowRoomForTest"/>, the one device (as it prints, e.g. <c>cuda:1</c>) whose stage reports that room;
    /// the other stages read their device. Null: every stage.</summary>
    internal string? GrowRoomForTestDevice { get; set; }

    /// <summary>Grows the attention caches of <paramref name="st"/> to <paramref name="toTokens"/> in place, keeping every row held (keys,
    /// values, the device indexer's keys and pooled groups; the waiting hidden rows are bounded and stay where they are): a held
    /// conversation that outgrows its context keeps being reused. Each stage is checked first against its room as
    /// <see cref="PlanSequenceContext"/> checks a new context: what its caches' growths allocate less what they free (a buffer an earlier
    /// attempt already grew counts as grown), and, while one cache's buffers move, the largest set of old buffers one cache replaces.
    /// Returns null when every cache grew, else the reason, with <paramref name="extraBytes"/> the bytes the caches gained or would gain.
    /// Each cache grows all or nothing (<see cref="Qwen4AttentionCache.GrowTo"/>); caches grown before a failed one keep their larger size,
    /// and a retry grows what is still short, its indexer included.</summary>
    internal string? TryGrowState(Qwen4DecodeState st, int toTokens, out long extraBytes)
    {
        st.ThrowIfDisposed();
        extraBytes = 0;
        int start = 0;
        while (start < _layerBackends.Length)
        {
            IBackend be = _layerBackends[start];
            int end = start;
            while (end < _layerBackends.Length && ReferenceEquals(_layerBackends[end], be)) end++;
            // extra: what the stage's caches gain now; moving: the most one cache holds twice while its rows move; pending: what the
            // indexers not yet live take at the grown capacity once they go live, after the moves.
            long extra = 0, moving = 0, pending = 0;
            int from = int.MaxValue;
            for (int i = start; i < end; i++)
            {
                if (st.Layers[i].Attention is not { } cache) continue;
                (long allocated, long replaced, long later) = cache.GrowthBytes(toTokens);
                extra += allocated - replaced;
                pending += later;
                moving = Math.Max(moving, replaced);
                from = Math.Min(from, cache.Capacity);
            }
            extraBytes += extra;
            if (from == int.MaxValue)
            {
                start = end;
                continue;
            }
            long room;
            bool check;
            if (GrowRoomForTest is long forced && (GrowRoomForTestDevice is null || GrowRoomForTestDevice == be.Device.ToString()))
            {
                room = forced;
                check = true;
            }
            else
            {
                DeviceMemoryUsage usage = be.Device.IsCpu ? default : be.GetDeviceMemoryUsage();
                room = usage.FreeBytes + usage.PoolIdleBytes - ContextHeadroomBytes;
                check = !be.Device.IsCpu && usage.FreeBytes > 0;
            }
            long need = extra + Math.Max(moving, pending);
            if (check && extra > 0 && need > room)
            {
                return $"growing the attention caches from {from:N0} to {toTokens:N0} tokens needs {need >> 20:N0} MB "
                    + $"on {be.Device} (layers [{start},{end})), and {Math.Max(0, room) >> 20:N0} MB is free there "
                    + $"beyond a {ContextHeadroomBytes >> 20} MB headroom";
            }
            start = end;
        }
        try
        {
            for (int i = 0; i < _cfg.NumLayers; i++) st.Layers[i].Attention?.GrowTo(_layerBackends[i], toTokens);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return $"growing the attention caches to {toTokens:N0} tokens failed: {ex.Message}";
        }
        return null;
    }

    /// <summary>Whether <see cref="TryRollBack"/> would take <paramref name="st"/> back to <paramref name="mark"/>: the state is whole and not
    /// shorter than the mark, at the mark's rotary position, and every attention layer's indexer is live as it was at the mark (and, on the
    /// host route, not past it).</summary>
    internal bool CanRollBack(Qwen4DecodeState st, StateMark mark)
    {
        if (st.Faulted || st.Length < mark.Length || st.PositionDelta != mark.PositionDelta) return false;
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (st.Layers[i].Attention is not { } cache) continue;
            if (cache.IndexerLive != mark.IndexerLive[i] || (cache.IndexerLive && !cache.DeviceIndexerLive && cache.Count != mark.Length))
                return false;
        }
        return true;
    }

    /// <summary>Copies what <paramref name="st"/> cannot recompute from its rows (see <see cref="StateMark"/>) at its current length.</summary>
    internal StateMark Mark(Qwen4DecodeState st)
    {
        st.ThrowIfDisposed();
        int n = _cfg.NumLayers;
        Tensor?[] conv = new Tensor?[n], recurrent = new Tensor?[n];
        Qwen4Rows?[] ple = new Qwen4Rows?[n];
        bool[] live = new bool[n];
        try
        {
            for (int i = 0; i < n; i++)
            {
                Qwen4LayerState layer = st.Layers[i];
                IBackend be = _layerBackends[i];
                if (layer.ConvHistory is { } history) conv[i] = CopyOf(be, history);
                if (layer.Recurrent is { } state) recurrent[i] = CopyOf(be, state);
                // Device steps keep the n-gram history in the ring (Qwen4Model.Ngram.cs); the copy takes the host table caught up from it.
                if (layer.PleGated is not null) CatchUpNgramHost(st, i);
                ple[i] = layer.PleGated?.Clone();
                live[i] = layer.Attention?.IndexerLive ?? false;
            }
        }
        catch
        {
            foreach (Tensor? t in conv) t?.Dispose();
            foreach (Tensor? t in recurrent) t?.Dispose();
            throw;
        }
        return new StateMark { Length = st.Length, PositionDelta = st.PositionDelta, Conv = conv, Recurrent = recurrent, Ple = ple,
            IndexerLive = live };
    }

    /// <summary>Takes <paramref name="st"/> back to <paramref name="mark"/>, taken on the same state: the copied state goes back into the
    /// state's own buffers (<see cref="IBackend.CopyInto"/>, which keeps each buffer's address, so a captured step reads the restored state;
    /// a whole-tensor <see cref="IBackend.CopyStrided"/> would bind a fresh buffer on CUDA and leave the graph on the freed one), the
    /// attention caches drop their rows past the mark, and the ids are cut to its length. False,
    /// with nothing changed, when it cannot: the state is shorter than the mark, faulted, or an attention layer's indexer went live after the
    /// mark (its waiting rows are gone) or runs on the host.</summary>
    internal bool TryRollBack(Qwen4DecodeState st, StateMark mark)
    {
        st.ThrowIfDisposed();
        if (!CanRollBack(st, mark)) return false;
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            Qwen4LayerState layer = st.Layers[i];
            IBackend be = _layerBackends[i];
            if (layer.ConvHistory is { } history && mark.Conv[i] is { } conv) be.CopyInto(history, conv);
            if (layer.Recurrent is { } state && mark.Recurrent[i] is { } recurrent) be.CopyInto(state, recurrent);
            if (mark.Ple[i] is { } ple)
            {
                layer.PleGated = ple.Clone();
                // The ring may hold positions past the mark: the next device step reloads it from the restored table.
                layer.PleRingThrough = 0;
            }
            layer.Attention?.RollBackTo(mark.Length);
        }
        st.Ids.RemoveRange(mark.Length, st.Ids.Count - mark.Length);
        return true;
    }

    /// <summary>A copy of <paramref name="source"/> made on <paramref name="be"/>, in a buffer of its own.</summary>
    private static Tensor CopyOf(IBackend be, Tensor source)
    {
        Tensor copy = new(source.Shape, source.DType);
        try
        {
            be.CopyStrided(copy, source, new StridedCopySpec(StridedView.Of(copy.Shape), StridedView.Of(source.Shape)));
        }
        catch
        {
            copy.Dispose();
            throw;
        }
        return copy;
    }
}
