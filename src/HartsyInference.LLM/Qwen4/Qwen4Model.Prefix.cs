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

    /// <summary>Device bytes the Gated DeltaNet layers of [<paramref name="start"/>, <paramref name="end"/>) hold for <see cref="MarksKept"/>
    /// marks: each mark copies every such layer's conv history and recurrent state (<see cref="Qwen4Config.DeltaNetStateBytes"/>).</summary>
    internal long StateMarkBytes(int start, int end)
    {
        int linear = 0;
        for (int i = start; i < end; i++)
            if (_cfg.IsLinear(i)) linear++;
        return (long)MarksKept * linear * _cfg.DeltaNetStateBytes();
    }

    /// <summary>Test hook: the device room every stage reports to <see cref="TryGrowState"/>, in bytes, the CPU included; null reads the device.</summary>
    internal long? GrowRoomForTest { get; set; }

    /// <summary>Grows the attention caches of <paramref name="st"/>, sized for <paramref name="fromTokens"/>, to <paramref name="toTokens"/> in
    /// place, keeping every row (keys, values, the device indexer's keys and pooled groups, the waiting rows): a held conversation that
    /// outgrows its context keeps being reused. Checked first against each device stage's room as <see cref="PlanSequenceContext"/> checks a
    /// new context, counting the larger caches and, while one layer's buffers move, its old ones. Returns null when it grew, else the reason
    /// it did not (nothing changed then), with <paramref name="extraBytes"/> the larger caches' extra bytes over every stage.</summary>
    internal string? TryGrowState(Qwen4DecodeState st, int fromTokens, int toTokens, out long extraBytes)
    {
        st.ThrowIfDisposed();
        extraBytes = 0;
        int start = 0;
        while (start < _layerBackends.Length)
        {
            IBackend be = _layerBackends[start];
            int end = start;
            while (end < _layerBackends.Length && ReferenceEquals(_layerBackends[end], be)) end++;
            long extra = AttentionReserveBytes(start, end, toTokens) - AttentionReserveBytes(start, end, fromTokens);
            bool attention = false;
            for (int i = start; i < end; i++) attention |= !_cfg.IsLinear(i);
            // While a layer's buffers move, its old keys and values are still held.
            long moving = attention ? (long)fromTokens * Qwen4Config.AttentionCacheBytesPerToken(_cfg.NumKvHeads, _cfg.HeadDim) : 0;
            long room;
            bool check;
            if (GrowRoomForTest is long forced)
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
            if (check && attention && extra + moving > room)
            {
                return $"growing the attention caches from {fromTokens:N0} to {toTokens:N0} tokens needs {(extra + moving) >> 20:N0} MB on {be.Device} "
                    + $"(layers [{start},{end})), and {Math.Max(0, room) >> 20:N0} MB is free there beyond a {ContextHeadroomBytes >> 20} MB headroom";
            }
            extraBytes += extra;
            start = end;
        }
        try
        {
            for (int i = 0; i < _cfg.NumLayers; i++) st.Layers[i].Attention?.GrowTo(_layerBackends[i], toTokens);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Each cache either grew or kept its buffers; the state stays whole, only the context it was sized for is unchanged.
            return $"growing the attention caches to {toTokens:N0} tokens failed: {ex.Message}";
        }
        return null;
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
        if (st.Faulted || st.Length < mark.Length || st.PositionDelta != mark.PositionDelta) return false;
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (st.Layers[i].Attention is not { } cache) continue;
            if (cache.IndexerLive != mark.IndexerLive[i] || (cache.IndexerLive && !cache.DeviceIndexerLive &&
                cache.Count != mark.Length)) return false;
        }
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
