using System.Diagnostics;
using HartsyInference.Engine.Services;
using Spectre.Console;

namespace HartsyInference.Cli.Dispatch;

/// <summary>Renders a service's <see cref="StepPreview"/> ticks as an in-place step counter on the current line.</summary>
/// <remarks>Safe to interleave with plain console writes because it holds no Spectre live display; call <see cref="Finish"/>
/// once the run ends to close the line.</remarks>
public sealed class ConsoleStepProgress : IProgress<StepPreview>
{
    private readonly string _label;
    private readonly string? _previewOutput;
    private readonly TextWriter? _writer;
    private readonly bool? _redirected;
    private string? _stage;
    private long _previousTick;
    private bool _wrote;

    /// <summary>Creates a counter that writes to <paramref name="writer"/> and treats the output as redirected or not as given, for tests.</summary>
    internal ConsoleStepProgress(string label, TextWriter writer, bool redirected)
        : this(label)
    {
        _writer = writer;
        _redirected = redirected;
    }

    /// <summary>Creates a counter labelled <paramref name="label"/> (e.g. "denoise", "mesh", "rollout").</summary>
    /// <param name="previewOutput">Optional PNG path for the latest static preview. Temporal previews are written
    /// beside it as numbered PNG frames on every tick.</param>
    public ConsoleStepProgress(string label, string? previewOutput = null)
    {
        _label = label;
        _previewOutput = previewOutput;
    }

    /// <inheritdoc/>
    public void Report(StepPreview value)
    {
        if (value.Stage is not null)
        {
            ReportStage(value);
            return;
        }
        long now = Stopwatch.GetTimestamp();
        // Interval since the previous tick, so a benchmark harness can read per-step cost off the log.
        string step = _previousTick == 0 ? "" : $" {Stopwatch.GetElapsedTime(_previousTick, now).TotalMilliseconds:F0} ms";
        _previousTick = now;
        string counter = value.TotalSteps > 0 ? $"{value.Step}/{value.TotalSteps}" : value.Step.ToString();
        string line = $"  {_label} [{counter}]{step}";
        int width = Redirected ? line.Length : LineWidth;
        Out.Write("\r" + line.PadRight(Math.Max(width, line.Length)));
        _wrote = true;
        WritePreview(value);
    }

    private int LineWidth => _writer is null ? Math.Min(Console.WindowWidth - 1, 120) : 120;

    private bool Redirected => _redirected ?? Console.IsOutputRedirected;

    private TextWriter Out => _writer ?? Console.Out;

    /// <summary>A staged tick: stage name, stage position, step and overall percent on one line. Redirected output gets one line when a stage starts and one when the run ends, not one per tick.</summary>
    private void ReportStage(StepPreview value)
    {
        string counter = value.TotalSteps > 0 ? $"{value.Step}/{value.TotalSteps}" : value.Step.ToString();
        string position = value.StageCount > 0 ? $" {value.StageIndex}/{value.StageCount}" : "";
        string percent = value.OverallFraction is float fraction ? $" {fraction * 100:F0}%" : "";
        string line = $"  {_label} {value.Stage}{position} [{counter}]{percent}";
        if (Redirected)
        {
            bool stageStart = !string.Equals(_stage, value.Stage, StringComparison.Ordinal);
            if (stageStart || value.OverallFraction >= 1f)
            {
                Out.WriteLine(line);
            }
            _stage = value.Stage;
            return;
        }
        int width = LineWidth;
        Out.Write("\r" + line.PadRight(Math.Max(width, line.Length)));
        _stage = value.Stage;
        _wrote = true;
    }

    /// <summary>Terminates the counter line if anything was ever reported.</summary>
    public void Finish()
    {
        if (_wrote)
        {
            if (_writer is null)
                AnsiConsole.WriteLine();
            else
                _writer.WriteLine();
            _wrote = false;
        }

        _previousTick = 0;
        _stage = null;
    }

    /// <summary>Writes an opt-in preview snapshot for terminals that cannot display pixels inline.</summary>
    private void WritePreview(StepPreview preview)
    {
        if (string.IsNullOrWhiteSpace(_previewOutput) || preview.PreviewRgb is null ||
            preview.PreviewWidth <= 0 || preview.PreviewHeight <= 0)
        {
            return;
        }

        string fullPath = Path.GetFullPath(_previewOutput);
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        File.WriteAllBytes(fullPath, PngEncoder.Encode(
            preview.PreviewRgb, preview.PreviewWidth, preview.PreviewHeight));
        if (preview.PreviewFramesRgb is not { Length: > 1 } frames)
        {
            return;
        }

        string directory = Path.GetDirectoryName(fullPath)!;
        string stem = Path.GetFileNameWithoutExtension(fullPath);
        for (int i = 0; i < frames.Length; i++)
        {
            string framePath = Path.Combine(directory, $"{stem}-{i:D4}.png");
            File.WriteAllBytes(framePath, PngEncoder.Encode(
                frames[i], preview.PreviewWidth, preview.PreviewHeight));
        }
    }
}
