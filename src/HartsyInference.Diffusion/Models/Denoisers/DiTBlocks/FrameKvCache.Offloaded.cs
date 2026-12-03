using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

// The offloaded cache. Each layer's rows live in host memory in the storage dtype, page-locked within a budget, with the last pair as
// written beside them when the storage is narrower. Two device buffers of one layer's rows (StagingRows) are taken by the layers in turn:
// a pass's write fills the frame's device rows and copies just those rows to the host; a read uploads only the rows the buffer does not hold
// yet; and while a layer computes, the next layer's rows are uploaded into the other buffer from page-locked memory, beside the compute.
// Every copy is queued in compute order except those ahead copies, which wait for the compute queued before them (the last reads of
// their buffer) and are awaited before the layer that reads them.
public sealed partial class FrameKvCache
{
    private readonly IHostRowTransfer? _transfer;
    private readonly HostLayer[]? _host;
    private readonly StagingRows[]? _staging;
    private long _pinnedBytes;
    private long _pinnedBudget;
    private long _processPinCap = -1;
    private StagingRows? _lastStaged;

    /// <summary>Host bytes of an offloaded cache that are page-locked; zero for a resident cache.</summary>
    public long PinnedBytes => _pinnedBytes;

    /// <summary>The most host memory an offloaded cache page-locks; rows past it stay in ordinary memory. It applies to the rows allocated
    /// after it is set (each layer's on its first write), so a caller sets it before the first frame.</summary>
    public long PinnedBudgetBytes
    {
        get => _pinnedBudget;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            _pinnedBudget = value;
        }
    }

    /// <summary>The process-wide page-lock cap (<see cref="PinnedHostMemory.ProcessCapBytes"/>), read once.</summary>
    private long ProcessPinCap()
    {
        if (_processPinCap < 0)
            _processPinCap = PinnedHostMemory.ProcessCapBytes(HostMemoryInfo.TotalBytes());
        return _processPinCap;
    }

    /// <summary>Bytes an offloaded cache holds on the host: its rows in <paramref name="storage"/> and, when that is narrower than
    /// <paramref name="written"/>, every layer's last pair as written.</summary>
    public static long OffloadedHostBytes(int layers, int frames, int tokensPerFrame, int hidden, DType storage, DType written) =>
        EstimateBytes(layers, frames, tokensPerFrame, hidden, storage) + LastPairBytes(layers, tokensPerFrame, hidden, written, storage);

    /// <summary>Device bytes of an offloaded cache: two buffers of one layer's rows in <paramref name="storage"/>.</summary>
    public static long OffloadedDeviceBytes(int frames, int tokensPerFrame, int hidden, DType storage) =>
        2 * EstimateBytes(1, frames, tokensPerFrame, hidden, storage);

    /// <summary>A pass's write of an offloaded layer: the slot goes into the device rows the attention reads, which first get the earlier
    /// frames' rows they lack, and the next layer's rows start uploading.</summary>
    private KvPrefix AppendOffloaded(int layer, int frame, Tensor keys, Tensor values)
    {
        StagingRows slot;
        try
        {
            RequireLayer(layer);
            Accept(keys, values);
            EnsureStaging();
            using (StageProfiler.Begin(_backend, WanStageLabels.FrameWise, WanStageLabels.KvUpload))
                slot = Stage(layer, frame);
        }
        catch
        {
            keys.Dispose();
            values.Dispose();
            throw;
        }
        WriteOffloaded(layer, frame, keys, values);
        using (StageProfiler.Begin(_backend, WanStageLabels.FrameWise, WanStageLabels.KvUpload))
            Prefetch(layer + 1 < Layers ? layer + 1 : 0, layer, frame);
        return Prefix(slot.Keys!, slot.Values!, frame);
    }

    /// <summary>Writes a slot of an offloaded layer: into the device buffer that holds the layer, if one does, and to the host rows. Takes
    /// over both tensors; when the storage is narrower they are copied to the host as the layer's last pair.</summary>
    private void WriteOffloaded(int layer, int frame, Tensor keys, Tensor values)
    {
        Tensor? narrowKeys = null, narrowValues = null;
        try
        {
            RequireLayer(layer);
            DType storage = Accept(keys, values);
            HostLayer host = _host![layer];
            EnsureHost(host, storage, keys.DType);
            // A copy handed to a reader is stale from here on.
            host.DropReads();
            long at = (long)frame * _tokens;
            if (Holding(layer) is { } slot)
            {
                WriteRows(slot.Keys!, keys, at);
                WriteRows(slot.Values!, values, at);
                _transfer!.Download(slot.Keys!, at, _tokens, host.Keys!.Row(at));
                _transfer.Download(slot.Values!, at, _tokens, host.Values!.Row(at));
                if (slot.ValidRows >= at)
                    slot.ValidRows = Math.Max(slot.ValidRows, at + _tokens);
            }
            else
            {
                Tensor k = keys.DType == storage ? keys : narrowKeys = Narrow(keys, storage);
                Tensor v = values.DType == storage ? values : narrowValues = Narrow(values, storage);
                _transfer!.Download(k, 0, _tokens, host.Keys!.Row(at));
                _transfer.Download(v, 0, _tokens, host.Values!.Row(at));
            }
            if (keys.DType != storage)
            {
                _transfer.Download(keys, 0, _tokens, host.LastKeys!.Row(0));
                _transfer.Download(values, 0, _tokens, host.LastValues!.Row(0));
                host.LastFrame = frame;
            }
            else
            {
                host.LastFrame = -1;
            }
            host.Written[frame] = true;
            host.SetReady(_transfer, _transfer.Fence());
        }
        finally
        {
            narrowKeys?.Dispose();
            narrowValues?.Dispose();
            keys.Dispose();
            values.Dispose();
        }
    }

    /// <summary>The device buffer layer <paramref name="layer"/> reads for frame <paramref name="frame"/>, holding rows 0 up to the frame's
    /// once its pending upload lands: the one that holds the layer, else the one the last read did not use.</summary>
    private StagingRows Stage(int layer, int frame)
    {
        if (frame > 0)
            RequireWritten(layer, _host![layer].Written, frame - 1);
        StagingRows slot = Holding(layer) ?? Claim(layer);
        if (!slot.Pending.IsNone)
        {
            _transfer!.AwaitOnDevice(slot.Pending);
            slot.Pending = HostTransferToken.None;
        }
        long need = (long)frame * _tokens;
        if (slot.ValidRows < need)
        {
            HostLayer host = _host![layer];
            _transfer!.Upload(host.Keys!.Row(slot.ValidRows), slot.Keys!, slot.ValidRows, need - slot.ValidRows, ahead: false);
            _transfer.Upload(host.Values!.Row(slot.ValidRows), slot.Values!, slot.ValidRows, need - slot.ValidRows, ahead: false);
            slot.ValidRows = need;
        }
        _lastStaged = slot;
        return slot;
    }

    /// <summary>Gives the buffer the last read did not use to <paramref name="layer"/>. An ahead upload still bound for it lands before the
    /// compute that writes it now.</summary>
    private StagingRows Claim(int layer)
    {
        StagingRows slot = ReferenceEquals(_staging![0], _lastStaged) ? _staging[1] : _staging[0];
        if (!slot.Pending.IsNone)
        {
            _transfer!.AwaitOnDevice(slot.Pending);
            slot.Pending = HostTransferToken.None;
        }
        slot.Layer = layer;
        slot.ValidRows = 0;
        return slot;
    }

    /// <summary>Starts uploading the rows layer <paramref name="next"/> reads for frame <paramref name="frame"/> into the buffer the current
    /// layer does not use, beside the current layer's compute. Only from page-locked rows: an upload from ordinary memory blocks the host,
    /// so that layer's rows upload when it is read. Rows a later write adds (the refined slot of the frame) are uploaded then.</summary>
    private void Prefetch(int next, int current, int frame)
    {
        HostLayer host = _host![next];
        long need = (long)frame * _tokens;
        if (next == current || need == 0 || host.Keys is not { Pinned: true } || host.Values is not { Pinned: true })
            return;
        StagingRows other = ReferenceEquals(_staging![0], _lastStaged) ? _staging[1] : _staging[0];
        if (other.Layer != next)
        {
            // An upload still bound for its old layer runs first on the same queue, so the new token covers it.
            other.Layer = next;
            other.ValidRows = 0;
        }
        if (other.ValidRows >= need)
            return;
        HostTransferToken keys = _transfer!.Upload(host.Keys.Row(other.ValidRows), other.Keys!, other.ValidRows, need - other.ValidRows, ahead: true);
        HostTransferToken values = _transfer.Upload(host.Values.Row(other.ValidRows), other.Values!, other.ValidRows, need - other.ValidRows, ahead: true);
        // Ahead copies land in the order they were queued: the values' token covers the keys' and any earlier one for this buffer.
        _transfer.Release(keys);
        _transfer.Release(other.Pending);
        other.Pending = values;
        other.ValidRows = need;
    }

    private StagingRows? Holding(int layer) =>
        _staging![0].Layer == layer ? _staging[0] : _staging[1].Layer == layer ? _staging[1] : null;

    /// <summary>A slot of an offloaded layer for a reader, copied to the device once the copies to the host have landed: the last pair as
    /// written when it is this slot's, else the slot's rows. An op reads the copy without uploading it again. Both are borrowed until the layer
    /// is written again.</summary>
    private (Tensor Keys, Tensor Values) ReadOffloaded(int layer, int frame)
    {
        RequireFrame(frame);
        RequireLayer(layer);
        HostLayer host = _host![layer];
        if (!host.Written[frame])
            throw new InvalidOperationException($"Layer {layer} has no keys and values stored in slot {frame}.");
        // The copy below reads the host rows through an op of the backend's, which the transfer does not order after its own downloads.
        host.WaitReady(_transfer!);
        if (host.LastFrame == frame)
        {
            host.LastKeysRead ??= ReadCopy(host.LastKeys!, 0);
            host.LastValuesRead ??= ReadCopy(host.LastValues!, 0);
            return (host.LastKeysRead, host.LastValuesRead);
        }
        long at = (long)frame * _tokens;
        host.ReadKeys[frame] ??= ReadCopy(host.Keys!, at);
        host.ReadValues[frame] ??= ReadCopy(host.Values!, at);
        return (host.ReadKeys[frame]!, host.ReadValues[frame]!);
    }

    /// <summary>One slot's host rows from <paramref name="first"/> copied into a tensor of the backend's.</summary>
    private Tensor ReadCopy(HostBlock block, long first)
    {
        using Tensor view = block.View(first, _tokens, _width);
        Tensor copy = new(view.Shape, view.DType);
        try
        {
            StridedCopies.SliceAxis(_backend, copy, view, axis: 0, start: 0, length: _tokens);
        }
        catch
        {
            copy.Dispose();
            throw;
        }
        return copy;
    }

    /// <summary>Slots 0 through <paramref name="lastFrame"/> of an offloaded layer copied from the host rows into fresh tensors.</summary>
    private (Tensor Keys, Tensor Values) JoinOffloaded(int layer, int lastFrame)
    {
        RequireLayer(layer);
        HostLayer host = _host![layer];
        RequireWritten(layer, host.Written, lastFrame);
        host.WaitReady(_transfer!);
        long rows = (long)(lastFrame + 1) * _tokens;
        Tensor keys = host.Keys!.Copy(rows, _width);
        try
        {
            return (keys, host.Values!.Copy(rows, _width));
        }
        catch
        {
            keys.Dispose();
            throw;
        }
    }

    /// <summary>The two device buffers, on the first write, once the slot extents and the storage dtype are known.</summary>
    private void EnsureStaging()
    {
        foreach (StagingRows slot in _staging!)
        {
            if (slot.Keys is not null)
                continue;
            slot.Keys = NewRowBuffer(_backend, (long)MaxFrames * _tokens, _width, _storage!.Value);
            slot.Values = NewRowBuffer(_backend, (long)MaxFrames * _tokens, _width, _storage.Value);
        }
    }

    /// <summary>A layer's host memory on its first write: the last pair as written first (a copy into ordinary memory blocks the host on
    /// every write), then the rows, each page-locked while the budget allows.</summary>
    private void EnsureHost(HostLayer host, DType storage, DType written)
    {
        if (written != storage && host.LastKeys is null)
        {
            host.LastKeys = Allocate(_tokens, written);
            host.LastValues = Allocate(_tokens, written);
        }
        if (host.Keys is not null)
            return;
        host.Keys = Allocate((long)MaxFrames * _tokens, storage);
        host.Values = Allocate((long)MaxFrames * _tokens, storage);
    }

    private HostBlock Allocate(long rows, DType dtype)
    {
        long rowBytes = dtype.ComputeByteCount(_width);
        long bytes = checked(rows * rowBytes);
        // Page-locked within this cache's budget and the process-wide cap (PinnedHostMemory), so concurrent clips cannot together lock what one
        // reading of free memory allowed each; a refused reservation or allocation falls back to ordinary memory.
        if (_pinnedBytes + bytes <= PinnedBudgetBytes && PinnedHostMemory.TryReserve(bytes, ProcessPinCap()))
        {
            if (_transfer!.TryAllocatePinned(bytes) is var pinned and not 0)
            {
                _pinnedBytes += bytes;
                return new HostBlock(_transfer, pinned, null, bytes, rowBytes, dtype);
            }
            PinnedHostMemory.Release(bytes);
        }
        return HostBlock.Pageable(bytes, rowBytes, dtype);
    }

    /// <summary>Waits for this cache's own copies (its ahead uploads, and a fence after everything it queued in compute order), then frees the
    /// device buffers and the host memory. Every block is released even when one release throws; the failures are thrown together after.</summary>
    private void DisposeOffloaded()
    {
        List<Exception>? failures = null;
        void Attempt(Action release)
        {
            try
            {
                release();
            }
            catch (Exception error)
            {
                (failures ??= []).Add(error);
            }
        }
        IHostRowTransfer transfer = _transfer!;
        foreach (StagingRows slot in _staging!)
        {
            HostTransferToken pending = slot.Pending;
            slot.Pending = HostTransferToken.None;
            Attempt(() => transfer.WaitOnHost(pending));
        }
        // Without the wait, a copy still in flight could write or read memory freed below; then the frees are not safe, so stop here.
        bool drained = failures is null;
        if (drained)
            Attempt(() => transfer.WaitOnHost(transfer.Fence()));
        drained = failures is null;
        foreach (StagingRows slot in _staging)
        {
            if (slot.Keys is { } keys) Attempt(() => FreeRowBuffer(_backend, keys));
            if (slot.Values is { } values) Attempt(() => FreeRowBuffer(_backend, values));
            (slot.Keys, slot.Values, slot.Layer) = (null, null, -1);
        }
        if (drained)
        {
            foreach (HostLayer host in _host!)
                host.Release(transfer, Attempt);
            _pinnedBytes = 0;
        }
        if (failures is not null)
            throw new AggregateException("The offloaded frame cache did not release cleanly.", failures);
    }

    /// <summary>One of the two device buffers of an offloaded cache: the layer it holds and how many of that layer's leading rows it holds
    /// (counting rows an ahead upload is still writing, whose token is <see cref="Pending"/>).</summary>
    private sealed class StagingRows
    {
        public Tensor? Keys { get; set; }

        public Tensor? Values { get; set; }

        public int Layer { get; set; } = -1;

        public long ValidRows { get; set; }

        public HostTransferToken Pending { get; set; }
    }

    /// <summary>One offloaded layer's host side: its rows, its last pair as written, the point its copies to the host reach, and the copies
    /// handed to readers.</summary>
    private sealed class HostLayer(int frames)
    {
        private HostTransferToken _ready;

        public bool[] Written { get; } = new bool[frames];

        public HostBlock? Keys { get; set; }

        public HostBlock? Values { get; set; }

        public HostBlock? LastKeys { get; set; }

        public HostBlock? LastValues { get; set; }

        public int LastFrame { get; set; } = -1;

        public Tensor? LastKeysRead { get; set; }

        public Tensor? LastValuesRead { get; set; }

        public Tensor?[] ReadKeys { get; } = new Tensor?[frames];

        public Tensor?[] ReadValues { get; } = new Tensor?[frames];

        /// <summary>Replaces the point the layer's copies to the host reach.</summary>
        public void SetReady(IHostRowTransfer transfer, HostTransferToken token)
        {
            transfer.Release(_ready);
            _ready = token;
        }

        /// <summary>Blocks until the layer's copies to the host have landed.</summary>
        public void WaitReady(IHostRowTransfer transfer)
        {
            HostTransferToken ready = _ready;
            _ready = HostTransferToken.None;
            transfer.WaitOnHost(ready);
        }

        public void DropReads()
        {
            LastKeysRead?.Dispose();
            LastValuesRead?.Dispose();
            (LastKeysRead, LastValuesRead) = (null, null);
            for (int f = 0; f < ReadKeys.Length; f++)
            {
                ReadKeys[f]?.Dispose();
                ReadValues[f]?.Dispose();
                (ReadKeys[f], ReadValues[f]) = (null, null);
            }
        }

        /// <summary>Releases everything the layer holds, each through <paramref name="attempt"/>, so one failure does not keep the rest.</summary>
        public void Release(IHostRowTransfer transfer, Action<Action> attempt)
        {
            HostTransferToken ready = _ready;
            _ready = HostTransferToken.None;
            attempt(() => transfer.Release(ready));
            attempt(DropReads);
            foreach (HostBlock? block in (HostBlock?[])[Keys, Values, LastKeys, LastValues])
                if (block is not null)
                    attempt(block.Free);
            (Keys, Values, LastKeys, LastValues) = (null, null, null, null);
            Array.Clear(Written);
        }
    }

    /// <summary>Host rows of one dtype: page-locked memory freed through its transfer and returned to <see cref="PinnedHostMemory"/>, or an
    /// ordinary buffer.</summary>
    private sealed unsafe class HostBlock(IHostRowTransfer? pinnedBy, nint pointer, NativeBuffer? buffer, long bytes, long rowBytes, DType dtype)
    {
        private nint _pointer = pointer;

        public bool Pinned => pinnedBy is not null;

        /// <summary>Rows in ordinary (pageable) host memory.</summary>
        public static HostBlock Pageable(long bytes, long rowBytes, DType dtype)
        {
            NativeBuffer buffer = new((nuint)bytes);
            return new HostBlock(null, (nint)buffer.Pointer, buffer, bytes, rowBytes, dtype);
        }

        /// <summary>The address of row <paramref name="row"/>.</summary>
        public nint Row(long row) => _pointer + (nint)(row * rowBytes);

        /// <summary>A borrowed tensor over <paramref name="rows"/> rows from <paramref name="first"/>.</summary>
        public Tensor View(long first, long rows, int width) => new((void*)Row(first), new TensorShape(rows, width), dtype);

        /// <summary>The leading <paramref name="rows"/> rows copied into a tensor the caller owns.</summary>
        public Tensor Copy(long rows, int width)
        {
            Tensor copy = new(new TensorShape(rows, width), dtype);
            new ReadOnlySpan<byte>((void*)_pointer, checked((int)(rows * rowBytes))).CopyTo(copy.AsSpan<byte>());
            return copy;
        }

        public void Free()
        {
            nint pointer = Interlocked.Exchange(ref _pointer, 0);
            if (pointer == 0)
                return;
            if (pinnedBy is null)
            {
                buffer!.Dispose();
                return;
            }
            try
            {
                pinnedBy.FreePinned(pointer);
            }
            finally
            {
                PinnedHostMemory.Release(bytes);
            }
        }
    }
}
