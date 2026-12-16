using System.ComponentModel;
using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Checks that an edited score kept the melody and meter of the original.</summary>
public sealed class ScoreCompareCommand : Command<ScoreCompareCommand.Settings>
{
    /// <summary>Options for <c>hartsy score compare</c>.</summary>
    public sealed class Settings : CommandSettings
    {
        /// <summary>The original score.</summary>
        [CommandArgument(0, "<before>")]
        [Description("The original ABC score file.")]
        public string Before { get; init; } = "";

        /// <summary>The edited score.</summary>
        [CommandArgument(1, "<after>")]
        [Description("The edited ABC score file.")]
        public string After { get; init; } = "";

        /// <summary>The voice to compare.</summary>
        [CommandOption("--voice")]
        [Description("vocal, ins or both (default).")]
        public string Voice { get; init; } = "both";

        /// <summary>Accept a different tempo.</summary>
        [CommandOption("--allow-tempo-change")]
        [Description("Accept a different quarter-note tempo.")]
        public bool AllowTempoChange { get; init; }

        /// <summary>Print the comparison as JSON.</summary>
        [CommandOption("--json")]
        [Description("Print the comparison as JSON.")]
        public bool Json { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        IReadOnlyList<ScoreVoiceName>? voices = null;
        if (!string.Equals(settings.Voice, "both", StringComparison.OrdinalIgnoreCase))
        {
            if (!Infra.ScoreFiles.TryVoice(settings.Voice, out ScoreVoiceName voice))
            {
                AnsiConsole.MarkupLine("[red]--voice takes vocal, ins or both.[/]");
                return 1;
            }
            voices = [voice];
        }
        try
        {
            ScoreComparison result = new ScoreService().Compare(Infra.ScoreFiles.Read(settings.Before), Infra.ScoreFiles.Read(settings.After), voices,
                settings.AllowTempoChange);
            if (settings.Json)
            {
                Infra.ScoreFiles.PrintJson(result, ScoreJsonContext.Default.ScoreComparison);
                return result.Match ? 0 : 1;
            }
            if (result.Match)
            {
                AnsiConsole.MarkupLine("[green]Match.[/] The melody and meter are the same.");
                return 0;
            }
            foreach (ScoreDifference difference in result.Differences)
            {
                string place = difference.Before is { } note ? $" (before: bar {difference.BeforeBar}, line {note.Range.Line}" : " (";
                place += difference.After is { } other ? $"{(difference.Before is null ? "" : "; ")}after: bar {difference.AfterBar}, line {other.Range.Line})" : ")";
                AnsiConsole.MarkupLine($"[red]difference[/] {Markup.Escape(difference.Message)}{(difference.NoteIndex > 0 ? Markup.Escape(place) : "")}");
            }
            return 1;
        }
        catch (Exception ex) when (Infra.ScoreFiles.IsRefusal(ex))
        {
            return Infra.ScoreFiles.Refuse(ex);
        }
    }
}
