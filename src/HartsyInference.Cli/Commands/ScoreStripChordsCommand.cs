using System.ComponentModel;
using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Services;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Removes the chord symbols from a score, leaving every other byte as it was.</summary>
public sealed class ScoreStripChordsCommand : Command<ScoreStripChordsCommand.Settings>
{
    /// <summary>Options for <c>hartsy score strip-chords</c>.</summary>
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

        /// <summary>The one voice whose melody is kept.</summary>
        [CommandOption("--keep-voice")]
        [Description("vocal or ins: keep only that voice's melody and replace the other voice with rests. Both melodies are kept when omitted.")]
        public string? KeepVoice { get; init; }

        /// <summary>Whether an existing output may be replaced.</summary>
        [CommandOption("--overwrite")]
        [Description("Replace the output file if it already exists.")]
        public bool Overwrite { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Out, "Pass the output file with -o.", out int exitCode)) return exitCode;
        ScoreVoiceName? keep = null;
        if (settings.KeepVoice is not null)
        {
            if (!Infra.ScoreFiles.TryVoice(settings.KeepVoice, out ScoreVoiceName voice))
            {
                AnsiConsole.MarkupLine("[red]--keep-voice takes vocal or ins.[/]");
                return 1;
            }
            keep = voice;
        }
        try
        {
            string stripped = new ScoreService().StripChords(Infra.ScoreFiles.Read(settings.File), keep);
            Infra.ScoreFiles.Write(settings.Out, stripped, settings.Overwrite, settings.File);
            AnsiConsole.MarkupLine($"[#9aa4af]saved[/] {Markup.Escape(settings.Out)}");
            return 0;
        }
        catch (Exception ex) when (Infra.ScoreFiles.IsRefusal(ex))
        {
            return Infra.ScoreFiles.Refuse(ex);
        }
    }
}
