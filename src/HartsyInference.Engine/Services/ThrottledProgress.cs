using System.Diagnostics;

namespace HartsyInference.Engine.Services;

/// <summary>Limits how often a fast tick source reaches a consumer: the first tick of each stage, the last tick of each stage and any tick at 1.0 always pass; the rest at most once per interval. The latest held tick is released when the stage changes or <see cref="Flush"/> runs, so a stage that stops early still ends on its true last tick.</summary>
internal sealed class ThrottledProgress : IProgress<StepPreview>
{
    private readonly IProgress<StepPreview> _inner;
    private readonly Func<long> _nowMs;
    private readonly long _intervalMs;
    private readonly object _gate = new();
    private string? _stage;
    private bool _started;
    private long _lastMs;
    private StepPreview _held;
    private bool _hasHeld;

    /// <summary>Creates a throttle in front of <paramref name="inner"/>. <paramref name="nowMs"/> is a monotonic clock in milliseconds; null uses the system one.</summary>
    public ThrottledProgress(IProgress<StepPreview> inner, long intervalMs = 100, Func<long>? nowMs = null)
    {
        ArgumentNullException.ThrowIfNull(inner);
        _inner = inner;
        _intervalMs = intervalMs;
        _nowMs = nowMs ?? (() => Stopwatch.GetTimestamp() * 1000 / Stopwatch.Frequency);
    }

    /// <inheritdoc/>
    public void Report(StepPreview value)
    {
        lock (_gate)
        {
            long now = _nowMs();
            bool newStage = !_started || !string.Equals(_stage, value.Stage, StringComparison.Ordinal);
            if (newStage)
                ReleaseHeld();
            bool last = (value.TotalSteps > 0 && value.Step >= value.TotalSteps) || value.OverallFraction >= 1f;
            if (newStage || last || now - _lastMs >= _intervalMs)
            {
                _started = true;
                _stage = value.Stage;
                _lastMs = now;
                _hasHeld = false;
                _inner.Report(value);
                return;
            }
            _held = value;
            _hasHeld = true;
        }
    }

    /// <summary>Releases the tick held back, if any.</summary>
    public void Flush()
    {
        lock (_gate)
            ReleaseHeld();
    }

    private void ReleaseHeld()
    {
        if (!_hasHeld)
            return;
        _hasHeld = false;
        _inner.Report(_held);
    }
}
