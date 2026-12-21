using System.ComponentModel;
using HartsyInference.Engine.Requests;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Checks a two-voice ABC score and lists every problem with its line and column.</summary>
public sealed class ScoreValidateCommand : Command<ScoreValidateCommand.Settings>
{
    /// <summary>Options for <c>hartsy score validate</c>.</summary>
    public sealed class Settings : CommandSettings
    {
        /// <summary>The score file.</summary>
        [CommandArgument(0, "<file>")]
        [Description("The ABC score file.")]
        public string File { get; init; } = "";

        /// <summary>Print the full report as JSON.</summary>
        [CommandOption("--json")]
        [Description("Print the report as JSON, with the score's facts when it is valid.")]
        public bool Json { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        try
        {
            ScoreValidationReport report = new HartsyInference.Engine.Services.ScoreService().Validate(Infra.ScoreFiles.Read(settings.File));
            if (settings.Json)
            {
                Infra.ScoreFiles.PrintJson(report, ScoreJsonContext.Default.ScoreValidationReport);
                return report.Valid ? 0 : 1;
            }
            Infra.ScoreFiles.PrintProblems(settings.File, report.Errors, "error", "red");
            Infra.ScoreFiles.PrintProblems(settings.File, report.Warnings, "warning", "yellow");
            if (report.Facts is { } facts)
            {
                AnsiConsole.MarkupLine($"[green]Valid.[/] {facts.Bpm} bpm, {facts.DurationQuarters} quarters ({facts.DurationSeconds:0.###} s), "
                    + $"Vocal {facts.Vocal.Notes.Count} notes, Ins {facts.Ins.Notes.Count} notes, {facts.Vocal.Bars.Count} bars.");
            }
            return report.Valid ? 0 : 1;
        }
        catch (Exception ex) when (Infra.ScoreFiles.IsRefusal(ex))
        {
            return Infra.ScoreFiles.Refuse(ex);
        }
    }
}
