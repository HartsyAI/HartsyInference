using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An <see cref="IHostRowTransfer"/> for CPU tests that reports page-locked memory and ahead copies like CUDA's, and records them: rows
/// uploaded in order and ahead, rows downloaded, host waits, and every token it handed out that was not consumed yet. By default every copy
/// lands at once. With <see cref="Late"/>, copies land only when the contract says they must have: a download when a later token is waited
/// for, or an op in compute order (an in-order upload) follows it; an ahead upload when a token at or after it is awaited. A caller that
/// skips a wait then reads stale bytes, as it could on a GPU.</summary>
public sealed unsafe class RecordingHostTransfer : IHostRowTransfer
{
    private readonly Dictionary<nint, long> _pinned = [];
    private readonly List<(long Sequence, Action Land)> _downloads = [];
    private readonly List<(long Sequence, Action Land)> _aheads = [];
    private BackendHostRowTransfer? _copies;
    private long _sequence = 1;
    private int _allocations, _aheadUploads;

    /// <summary>Inject a failure before the numbered allocation succeeds. Zero disables injection.</summary>
    internal int FailAllocation { get; init; }

    /// <summary>Inject a failure before the numbered asynchronous upload is submitted.</summary>
    internal int FailAheadUpload { get; init; }

    internal int HostWaitFailures { get; set; }

    internal int DeviceWaitFailures { get; set; }

    internal int FenceFailures { get; set; }

    internal int FreeFailures { get; set; }

    internal Tensor? LastAheadTarget { get; private set; }

    /// <summary>Whether <see cref="TryAllocatePinned"/> grants memory.</summary>
    public bool Pins { get; init; } = true;

    /// <summary>Whether copies land late, only when a wait or an ordered op requires them.</summary>
    public bool Late { get; init; }

    /// <summary>Tokens handed out and not yet awaited, waited for or released.</summary>
    public HashSet<nint> Outstanding { get; } = [];

    /// <summary>Every upload: its rows and whether it ran ahead.</summary>
    public List<(long Rows, bool Ahead)> Uploads { get; } = [];

    /// <summary>Rows downloaded so far.</summary>
    public long DownloadedRows { get; private set; }

    /// <summary>Times the host waited for copies.</summary>
    public int HostWaits { get; private set; }

    /// <summary>Page-locked bytes held now.</summary>
    public long PinnedBytes => _pinned.Values.Sum();

    /// <summary>A CPU backend that offers this transfer as its own and otherwise reports what the CPU does (no VRAM, no streaming cache).</summary>
    public IBackend Wrap(CpuBackend cpu)
    {
        IBackend backend = ReportedVramBackend.Wrap(cpu, freeBytes: 0, totalBytes: 0, out ReportedVramBackend reported);
        reported.StreamingCache = null;
        reported.HostRowTransfer = this;
        _copies = new BackendHostRowTransfer(cpu);
        return backend;
    }

    /// <inheritdoc/>
    public nint TryAllocatePinned(long bytes)
    {
        if (!Pins)
            return 0;
        if (++_allocations == FailAllocation)
            throw new InvalidOperationException("Injected pinned allocation failure.");
        nint block = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        _pinned[block] = bytes;
        return block;
    }

    /// <inheritdoc/>
    public void FreePinned(nint host)
    {
        if (FreeFailures > 0)
        {
            FreeFailures--;
            throw new InvalidOperationException("Injected pinned free failure.");
        }
        if (!_pinned.Remove(host))
            throw new InvalidOperationException("Freed memory this transfer did not page-lock, or freed it twice.");
        NativeMemory.AlignedFree((void*)host);
    }

    /// <inheritdoc/>
    public void Download(Tensor source, long firstRow, long rowCount, nint host)
    {
        DownloadedRows += rowCount;
        if (!Late)
        {
            _copies!.Download(source, firstRow, rowCount, host);
            return;
        }
        // The source is read now (its device copy may be freed right after, in compute order); the host bytes land later.
        long bytes = rowCount * source.DType.ComputeByteCount(source.Shape[1]);
        byte[] snapshot = new byte[bytes];
        fixed (byte* staged = snapshot)
            _copies!.Download(source, firstRow, rowCount, (nint)staged);
        _downloads.Add((_sequence++, () => snapshot.CopyTo(new Span<byte>((void*)host, snapshot.Length))));
    }

    /// <inheritdoc/>
    public HostTransferToken Upload(nint host, Tensor target, long firstRow, long rowCount, bool ahead)
    {
        if (ahead && ++_aheadUploads == FailAheadUpload)
            throw new InvalidOperationException("Injected ahead upload failure.");
        if (ahead) LastAheadTarget = target;
        Uploads.Add((rowCount, ahead));
        if (!Late || !ahead)
        {
            // In compute order: every download queued before it has landed.
            LandDownloads(long.MaxValue);
            _copies!.Upload(host, target, firstRow, rowCount, ahead: false);
            return ahead ? NewToken() : HostTransferToken.None;
        }
        long sequence = _sequence++;
        _aheads.Add((sequence, () =>
        {
            LandDownloads(sequence);
            _copies!.Upload(host, target, firstRow, rowCount, ahead: false);
        }));
        return NewToken(sequence);
    }

    /// <inheritdoc/>
    public HostTransferToken Fence()
    {
        if (FenceFailures > 0)
        {
            FenceFailures--;
            throw new InvalidOperationException("Injected fence failure.");
        }
        return NewToken();
    }

    /// <inheritdoc/>
    public void AwaitOnDevice(HostTransferToken token)
    {
        if (!token.IsNone && DeviceWaitFailures > 0)
        {
            DeviceWaitFailures--;
            throw new InvalidOperationException("Injected device wait failure.");
        }
        Consume(token);
        LandAheads(token.Handle);
    }

    /// <inheritdoc/>
    public void WaitOnHost(HostTransferToken token)
    {
        HostWaits++;
        if (!token.IsNone && HostWaitFailures > 0)
        {
            HostWaitFailures--;
            throw new InvalidOperationException("Injected host wait failure.");
        }
        Consume(token);
        LandAheads(token.Handle);
        LandDownloads(token.Handle);
    }

    /// <inheritdoc/>
    public void Release(HostTransferToken token) => Consume(token);

    /// <summary>Copies still waiting to land.</summary>
    public int Pending => _downloads.Count + _aheads.Count;

    private void LandDownloads(long upTo) => Land(_downloads, upTo);

    private void LandAheads(long upTo) => Land(_aheads, upTo);

    private static void Land(List<(long Sequence, Action Land)> queue, long upTo)
    {
        while (queue.Count > 0 && queue[0].Sequence <= upTo)
        {
            Action land = queue[0].Land;
            queue.RemoveAt(0);
            land();
        }
    }

    private HostTransferToken NewToken(long sequence = 0)
    {
        HostTransferToken token = new((nint)(sequence == 0 ? _sequence++ : sequence));
        Outstanding.Add(token.Handle);
        return token;
    }

    private void Consume(HostTransferToken token)
    {
        if (!token.IsNone && !Outstanding.Remove(token.Handle))
            throw new InvalidOperationException($"Token {token.Handle} was consumed twice or never handed out.");
    }
}
