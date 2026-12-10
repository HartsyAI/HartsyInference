using System.Diagnostics;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads the n-gram table's byte range into host memory on a low-priority background thread, so the random row reads of decode hit warm pages.
/// The table stays a view of the mapped file; this only asks the OS to bring it in. Dispose cancels the thread and waits for it, so it must be released
/// before the mapping it touches.</summary>
internal sealed unsafe class Qwen4PleWarmup : IDisposable
{
    private const long ChunkBytes = 32L << 20;
    // Warmed pages are clean file-backed pages the OS drops under pressure, so auto needs only a margin over the table, not room for every other consumer.
    private const double AutoRamFactor = 1.25;

    private readonly CancellationTokenSource _cancel = new();
    private readonly Thread? _thread;
    private readonly byte* _start;
    private readonly long _length;
    private readonly Action? _onComplete;
    private readonly string _label;
    private long _touched;
    private int _disposed;

    private Qwen4PleWarmup(byte* start, long length, bool run, Action? onComplete, string label)
    {
        _onComplete = onComplete;
        _label = label;
        _start = start;
        _length = length;
        if (!run) return;
        _thread = new Thread(Run) { IsBackground = true, Priority = ThreadPriority.Lowest, Name = "qwen4-ple-warmup" };
        _thread.Start();
    }

    /// <summary>Whether the warm-up thread was started.</summary>
    public bool IsRunning => _thread is not null;

    /// <summary>Bytes the thread has brought in so far.</summary>
    public long BytesTouched => Interlocked.Read(ref _touched);

    /// <summary>Whether <paramref name="mode"/> (the <c>vram.qwen4PleWarmup</c> value: unset or <c>auto</c>, <c>on</c>, <c>off</c>) warms a table of
    /// <paramref name="tableBytes"/> when <paramref name="availableRam"/> bytes of host memory are free; <paramref name="chosen"/> names the outcome.</summary>
    public static bool Decide(string? mode, long tableBytes, long? availableRam, out string chosen)
    {
        switch (mode?.Trim().ToLowerInvariant())
        {
            case "on": chosen = "on"; return true;
            case "off": chosen = "off"; return false;
            case null or "" or "auto":
                bool fits = availableRam is { } free && free >= (long)(tableBytes * AutoRamFactor);
                chosen = fits ? "auto (on: free host RAM is at least 1.25 times the table)" : "auto (off: free host RAM is under 1.25 times the table or unknown)";
                return fits;
            default: throw new ArgumentException($"vram.qwen4PleWarmup is '{mode}'; expected auto, on or off.", nameof(mode));
        }
    }

    /// <summary>Starts a warm-up of the table's byte range when <see cref="Decide"/> says so, and logs one line with the mode and the table size.
    /// The caller disposes it before the mapping that holds <paramref name="start"/>.</summary>
    public static Qwen4PleWarmup Begin(byte* start, long tableBytes, Action? onComplete = null, string label = "n-gram table")
    {
        bool run = Decide(EngineKnobs.Qwen4PleWarmup.Value, tableBytes, HostMemoryInfo.AvailableBytes(), out string chosen);
        Logs.Info($"[qwen4] {label} warm-up: {chosen}, table {tableBytes >> 20} MiB.");
        return new Qwen4PleWarmup(start, tableBytes, run, onComplete, label);
    }

    /// <summary>A warm-up that was decided elsewhere; for tests and callers that own the decision.</summary>
    public static Qwen4PleWarmup Start(byte* start, long length, bool run, Action? onComplete = null) => new(start, length, run, onComplete, "table");

    /// <summary>Linux fills a chunk with <c>MADV_POPULATE_READ</c>, which reads and maps it before returning; where that is missing, and on Windows,
    /// a prefetch hint is followed by a touch of every page.</summary>
    private void Run()
    {
        CancellationToken token = _cancel.Token;
        long page = Environment.SystemPageSize;
        long begin = Stopwatch.GetTimestamp();
        bool populate = true;
        byte sink = 0;
        for (long offset = 0; offset < _length && !token.IsCancellationRequested; offset += ChunkBytes)
        {
            long length = Math.Min(ChunkBytes, _length - offset);
            if (populate && !HostMemoryPrefetch.Populate(_start + offset, length)) populate = false;
            if (!populate)
            {
                HostMemoryPrefetch.Prefetch(_start + offset, length);
                // The touch waits for the pages the hint queued, which paces the loop and keeps the thread inside the range a chunk at a time.
                for (long o = 0; o < length && !token.IsCancellationRequested; o += page) sink ^= _start[offset + o];
            }
            Interlocked.Add(ref _touched, length);
        }
        GC.KeepAlive(sink);
        double seconds = Stopwatch.GetElapsedTime(begin).TotalSeconds;
        long done = BytesTouched;
        string how = populate ? "MADV_POPULATE_READ" : "prefetch hint and touch";
        if (done >= _length)
        {
            _onComplete?.Invoke();
            Logs.Info($"[qwen4] {_label} warm-up finished: {done >> 20} MiB in {seconds:F1} s ({done / 1e6 / Math.Max(seconds, 1e-3):F0} MB/s, {how}).");
        }
        else
        {
            Logs.Warning($"[qwen4] {_label} warm-up stopped early at {done >> 20} of {_length >> 20} MiB after {seconds:F1} s.");
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _cancel.Cancel();
        _thread?.Join();
        _cancel.Dispose();
    }
}
