using System.Diagnostics;
using System.Globalization;
using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;

namespace HartsyInference.Diffusion.Diagnostics;

/// <summary>Wall time of the stages of one MiniMax-H3 generation or chain segment, logged at info level once per phase.
/// Each <see cref="Lap"/> waits for every device the generation uses and charges the time since the previous lap to its
/// stage, so the stages of a phase add up to the phase's total and device work lands on the stage that queued it.</summary>
/// <remarks><para>A generation logs two phases. "prep" runs from the recipe's entry through the first denoise step's
/// progress report; "finish" runs from the last step's report through the result. The steps between them are logged by
/// the pipeline's own per-step lines. On the CLI, the console counter's interval before a segment's first step is the
/// previous segment's "finish", the chain's carry line and this segment's "prep".</para>
/// <para>The laps sync the devices, which changes how device work overlaps the host, so the recipe builds a clock only
/// under <c>diagnostics.stageProfile</c> (off by default); a default generation holds no clock and adds no sync. The laps
/// sit only at stage boundaries (a handful per phase, one per encode chunk), never inside the denoise loop, and only where
/// no tensor is between its creation and its owner, so a device error surfacing at a lap leaks nothing. The clock
/// allocates no tensors. A generation that throws or is cancelled logs no line for the phase it was in.</para></remarks>
public sealed class MiniMaxH3StageClock
{
    private readonly IBackend[] _devices;
    private readonly Action<string>? _sink;
    private readonly List<(string Stage, long Ticks, int Count)> _parts = [];
    private readonly List<string> _notes = [];
    private long _phaseStart;
    private long _mark;
    private long _d2hStart;

    /// <param name="label">Names the generation in every line, for example "segment 2/3".</param>
    /// <param name="devices">Every device the generation uses; nulls and repeats are dropped.</param>
    /// <param name="sink">Receives each line as well as the log (a test seam).</param>
    public MiniMaxH3StageClock(string label, IReadOnlyList<IBackend?> devices, Action<string>? sink = null)
    {
        ArgumentNullException.ThrowIfNull(devices);
        Label = label;
        List<IBackend> distinct = new List<IBackend>(devices.Count);
        foreach (IBackend? device in devices)
        {
            if (device is not null && !distinct.Exists(seen => ReferenceEquals(seen, device)))
            {
                distinct.Add(device);
            }
        }
        _devices = [.. distinct];
        _sink = sink;
        _phaseStart = _mark = Stopwatch.GetTimestamp();
        _d2hStart = D2hSyncs();
    }

    /// <summary>The generation's name in each line.</summary>
    public string Label { get; }

    /// <summary>Waits for every device, then charges the time since the previous lap to <paramref name="stage"/>. A stage
    /// lapped again (one per encode chunk, or an attempt that was retried) accumulates and shows its count.</summary>
    public void Lap(string stage)
    {
        foreach (IBackend device in _devices)
        {
            device.Sync();
        }
        long now = Stopwatch.GetTimestamp();
        long elapsed = now - _mark;
        _mark = now;
        int index = _parts.FindIndex(part => part.Stage == stage);
        if (index < 0)
        {
            _parts.Add((stage, elapsed, 1));
        }
        else
        {
            (string name, long ticks, int count) = _parts[index];
            _parts[index] = (name, ticks + elapsed, count + 1);
        }
    }

    /// <summary>Adds a fact to the phase's line (a cache hit, what was uploaded, whether the DiT stayed resident).</summary>
    public void Note(string note) => _notes.Add(note);

    /// <summary>Logs the phase's line and starts the next phase from the last lap. Time after the last lap is not in the
    /// phase; lap before flushing.</summary>
    /// <returns>The line that was logged.</returns>
    public string Flush(string phase)
    {
        long d2h = D2hSyncs();
        string line = Format(phase, _parts, _mark - _phaseStart, d2h - _d2hStart, _notes);
        Logs.Info(line);
        _sink?.Invoke(line);
        Restart();
        return line;
    }

    /// <summary>Drops what was recorded since the last flush and starts the next phase now, without syncing (the denoise
    /// steps between the phases are logged by the pipeline).</summary>
    public void Restart()
    {
        _parts.Clear();
        _notes.Clear();
        _phaseStart = _mark = Stopwatch.GetTimestamp();
        _d2hStart = D2hSyncs();
    }

    /// <summary>One phase's line: each stage in the order first lapped, the total, the lazy device-to-host syncs the phase
    /// caused, and the notes.</summary>
    internal string Format(string phase, IReadOnlyList<(string Stage, long Ticks, int Count)> parts, long totalTicks,
        long d2hSyncs, IReadOnlyList<string> notes)
    {
        StringBuilder text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture, $"[MiniMaxH3] stages {Label} {phase}:");
        foreach ((string stage, long ticks, int count) in parts)
        {
            text.Append(CultureInfo.InvariantCulture, $" {stage} {Ms(ticks):F0} ms");
            if (count > 1)
            {
                text.Append(CultureInfo.InvariantCulture, $" (x{count})");
            }
            text.Append(" |");
        }
        text.Append(CultureInfo.InvariantCulture, $" total {Ms(totalTicks):F0} ms | d2h syncs {d2hSyncs}");
        foreach (string note in notes)
        {
            text.Append(" | ").Append(note);
        }
        return text.ToString();
    }

    private static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;

    private long D2hSyncs()
    {
        long total = 0;
        foreach (IBackend device in _devices)
        {
            total += device.GetD2hSyncCount();
        }
        return total;
    }

    /// <summary>Megabytes of <paramref name="weights"/>, for a note on what an upload moved.</summary>
    public static string Megabytes(IEnumerable<HartsyInference.Core.Tensors.Tensor> weights) =>
        (weights.Sum(static t => t.DType.ComputeByteCount(t.ElementCount)) / (1024.0 * 1024.0))
        .ToString("F0", CultureInfo.InvariantCulture) + " MB";
}
