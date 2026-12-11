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
        return new StateMark { Length = st.Length, PositionDelta = st.PositionDelta, Conv = conv, Recurrent = recurrent, Ple = ple, IndexerLive = live };
    }

    /// <summary>Takes <paramref name="st"/> back to <paramref name="mark"/>, taken on the same state: the copied state goes back in place (so
    /// a captured step's buffers stay the same), the attention caches drop their rows past the mark, and the ids are cut to its length. False,
    /// with nothing changed, when it cannot: the state is shorter than the mark, faulted, or an attention layer's indexer went live after the
    /// mark (its waiting rows are gone) or runs on the host.</summary>
    internal bool TryRollBack(Qwen4DecodeState st, StateMark mark)
    {
        st.ThrowIfDisposed();
        if (st.Faulted || st.Length < mark.Length || st.PositionDelta != mark.PositionDelta) return false;
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (st.Layers[i].Attention is not { } cache) continue;
            if (cache.IndexerLive != mark.IndexerLive[i] || (cache.IndexerLive && !cache.DeviceIndexerLive && cache.Count != mark.Length)) return false;
        }
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            Qwen4LayerState layer = st.Layers[i];
            IBackend be = _layerBackends[i];
            if (layer.ConvHistory is { } history && mark.Conv[i] is { } conv) CopyInto(be, history, conv);
            if (layer.Recurrent is { } state && mark.Recurrent[i] is { } recurrent) CopyInto(be, state, recurrent);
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

    /// <summary>A copy of <paramref name="source"/> made on <paramref name="be"/>.</summary>
    private static Tensor CopyOf(IBackend be, Tensor source)
    {
        Tensor copy = new(source.Shape, source.DType);
        try
        {
            CopyInto(be, copy, source);
        }
        catch
        {
            copy.Dispose();
            throw;
        }
        return copy;
    }

    /// <summary>Copies <paramref name="source"/> into <paramref name="destination"/> (same shape) on <paramref name="be"/>, bit for bit.</summary>
    private static void CopyInto(IBackend be, Tensor destination, Tensor source) =>
        be.CopyStrided(destination, source, new StridedCopySpec(StridedView.Of(destination.Shape), StridedView.Of(source.Shape)));
}
