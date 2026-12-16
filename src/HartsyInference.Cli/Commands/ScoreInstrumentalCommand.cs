using System.ComponentModel;
using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Moves the vocal melody of a score to the instrumental voice.</summary>
public sealed class ScoreInstrumentalCommand : Command<ScoreInstrumentalCommand.Settings>
{
    /// <summary>Options for <c>hartsy score instrumental</c>.</summary>
    public sealed class Settings : CommandSettings
    {
        /// <summary>The score file.</summary>
        [CommandArgument(0, "<file>")]
        [Description("The ABC score file.")]
        public string File { get; init; } = "";

        /// <summary>File to write.</summary>
        [CommandOption("-o|--out")]
        [Description("Output score file. It must not be the source.")]
        public string Out { get; init; } = "";

        /// <summary>What to do where an instrumental note sounds under a vocal note.</summary>
        [CommandOption("--overlap")]
        [Description("vocal (default): the vocal note wins and the instrumental note keeps what is left; error: refuse the score.")]
        public string Overlap { get; init; } = "vocal";

        /// <summary>Write a score without chord symbols.</summary>
        [CommandOption("--drop-chords")]
        [Description("Write the score without chord symbols.")]
        public bool DropChords { get; init; }

        /// <summary>Whether an existing output may be replaced.</summary>
        [CommandOption("--overwrite")]
        [Description("Replace the output file if it already exists.")]
        public bool Overwrite { get; init; }

        /// <summary>Print what changed as JSON.</summary>
        [CommandOption("--json")]
        [Description("Print what changed as JSON.")]
        public bool Json { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Out, "Pass the output file with -o.", out int exitCode)) return exitCode;
        if (!Enum.TryParse(settings.Overlap, ignoreCase: true, out OverlapPolicy overlap) || !Enum.IsDefined(overlap))
        {
            AnsiConsole.MarkupLine("[red]--overlap takes vocal or error.[/]");
            return 1;
        }
        try
        {
            InstrumentalResult result = new ScoreService().Instrumental(Infra.ScoreFiles.Read(settings.File), overlap, !settings.DropChords);
            Infra.ScoreFiles.Write(settings.Out, result.Text, settings.Overwrite, settings.File);
            if (settings.Json)
            {
                Infra.ScoreFiles.PrintJson(result with { Text = "" }, ScoreJsonContext.Default.InstrumentalResult);
                return 0;
            }
            AnsiConsole.MarkupLine($"[#9aa4af]saved[/] {Markup.Escape(settings.Out)}");
            AnsiConsole.MarkupLine($"{result.VocalNotes} vocal notes moved; {result.UnalteredInsNotes} of {result.InsNotes} instrumental notes untouched, "
                + $"{result.Changed.Count} cut by the vocal.");
            foreach (ChangedInsNote note in result.Changed)
            {
                AnsiConsole.MarkupLine($"  instrumental note {note.Index + 1} (line {note.Note.Range.Line}) keeps {note.Retained.Count} part(s).");
            }
            return 0;
        }
        catch (Exception ex) when (Infra.ScoreFiles.IsRefusal(ex))
        {
            return Infra.ScoreFiles.Refuse(ex);
        }
    }
}
