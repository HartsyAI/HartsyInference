using System.Globalization;
using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Services;

/// <summary>The progress sink a run uses when its caller gave none: one Info line when a stage starts, then one each time the overall
/// progress passes another tenth, so a long run does not look stuck in the log.</summary>
internal sealed class LoggedProgress(string tag) : IProgress<StepPreview>
{
    private const int Tenths = 10;

    private readonly object _gate = new();
    private string? _stage;
    private int _lastTenth = -1;

    /// <inheritdoc/>
    public void Report(StepPreview value)
    {
        string line;
        lock (_gate)
        {
            bool newStage = !string.Equals(_stage, value.Stage, StringComparison.Ordinal);
            int tenth = value.OverallFraction is float fraction ? (int)(Math.Clamp(fraction, 0f, 1f) * Tenths) : _lastTenth;
            if (!newStage && tenth <= _lastTenth)
            {
                return;
            }
            _stage = value.Stage;
            _lastTenth = Math.Max(_lastTenth, tenth);
            line = Format(value);
        }
        Logs.Info($"{tag} {line}");
    }

    private static string Format(StepPreview value)
    {
        string stage = value.Stage ?? "run";
        string position = value.StageCount > 0 ? $" {value.StageIndex}/{value.StageCount}" : "";
        string steps = value.TotalSteps > 0 ? $"{value.Step}/{value.TotalSteps}" : value.Step.ToString(CultureInfo.InvariantCulture);
        string percent = value.OverallFraction is float f ? $", {f * 100:0}%" : "";
        return $"{stage}{position}: {steps}{percent}";
    }
}
