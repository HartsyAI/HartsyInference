using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An <see cref="IHostRowTransfer"/> for CPU tests that reports page-locked memory and ahead copies like CUDA's, does every copy at
/// once through the backend's ops, and records them: rows uploaded in order and ahead, rows downloaded, host waits, and every token it
/// handed out that was not consumed yet.</summary>
public sealed unsafe class RecordingHostTransfer : IHostRowTransfer
{
    private readonly Dictionary<nint, long> _pinned = [];
    private BackendHostRowTransfer? _copies;
    private nint _nextToken = 1;

    /// <summary>Whether <see cref="TryAllocatePinned"/> grants memory.</summary>
    public bool Pins { get; init; } = true;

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
        nint block = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        _pinned[block] = bytes;
        return block;
    }

    /// <inheritdoc/>
    public void FreePinned(nint host)
    {
        if (!_pinned.Remove(host))
            throw new InvalidOperationException("Freed memory this transfer did not page-lock, or freed it twice.");
        NativeMemory.AlignedFree((void*)host);
    }

    /// <inheritdoc/>
    public void Download(Tensor source, long firstRow, long rowCount, nint host)
    {
        DownloadedRows += rowCount;
        _copies!.Download(source, firstRow, rowCount, host);
    }

    /// <inheritdoc/>
    public HostTransferToken Upload(nint host, Tensor target, long firstRow, long rowCount, bool ahead)
    {
        Uploads.Add((rowCount, ahead));
        _copies!.Upload(host, target, firstRow, rowCount, ahead: false);
        return ahead ? NewToken() : HostTransferToken.None;
    }

    /// <inheritdoc/>
    public HostTransferToken Fence() => NewToken();

    /// <inheritdoc/>
    public void AwaitOnDevice(HostTransferToken token) => Consume(token);

    /// <inheritdoc/>
    public void WaitOnHost(HostTransferToken token)
    {
        HostWaits++;
        Consume(token);
    }

    /// <inheritdoc/>
    public void Release(HostTransferToken token) => Consume(token);

    /// <inheritdoc/>
    public void Synchronize() { }

    private HostTransferToken NewToken()
    {
        HostTransferToken token = new(_nextToken++);
        Outstanding.Add(token.Handle);
        return token;
    }

    private void Consume(HostTransferToken token)
    {
        if (!token.IsNone && !Outstanding.Remove(token.Handle))
            throw new InvalidOperationException($"Token {token.Handle} was consumed twice or never handed out.");
    }
}
