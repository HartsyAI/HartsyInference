using System.ComponentModel;
using System.Globalization;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Requests;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Reports how much audio a model's context leaves behind a score and the prompt, without planning or rendering anything.</summary>
public sealed class ScoreBudgetCommand : Command<ScoreBudgetCommand.Settings>
{
    /// <summary>Options for <c>hartsy score budget</c>.</summary>
    public sealed class Settings : MemoryPlacementCliSettings
    {
        /// <summary>The score file.</summary>
        [CommandArgument(0, "<file>")]
        [Description("The ABC score file.")]
        public string File { get; init; } = "";

        /// <summary>Model id.</summary>
        [CommandOption("-m|--model")]
        [Description("Model that plans a score: yue2 (default), optionally 'id:variant'.")]
        public string Model { get; init; } = "yue2";

        /// <summary>Optional local checkpoint override.</summary>
        [CommandOption("--model-path")]
        [Description("Optional local checkpoint override.")]
        public string? ModelPath { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>The lyrics, which the context also holds.</summary>
        [CommandOption("--lyrics")]
        [Description("The lyrics the song would be sung with.")]
        public string Lyrics { get; init; } = "";

        /// <summary>The genre tags.</summary>
        [CommandOption("-g|--genre")]
        [Description("The genre tags.")]
        public string Genre { get; init; } = "";

        /// <summary>Duration in seconds.</summary>
        [CommandOption("-d|--duration")]
        [Description("Duration in seconds to compare the budget with.")]
        public int? Duration { get; init; }

        /// <summary>Planning mode.</summary>
        [CommandOption("--cot")]
        [Description("Planning mode: full (default), melody or off.")]
        public string Cot { get; init; } = "";

        /// <summary>Print the budget as JSON.</summary>
        [CommandOption("--json")]
        [Description("Print the budget as JSON.")]
        public bool Json { get; init; }
    }

    /// <summary>Use the same request policy for score validation and its token budget.</summary>
    internal static MusicRequest BuildRequest(Settings settings, string abc) => new()
    {
        Prompt = settings.Lyrics,
        Genre = settings.Genre,
        Duration = settings.Duration,
        Yue2Cot = settings.Cot,
        Yue2Abc = abc,
        Memory = settings.Policy(),
    };

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        try
        {
            MusicRequest request = BuildRequest(settings, Infra.ScoreFiles.Read(settings.File));
            ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Music);
            using CancellationTokenSource cts = new CancellationTokenSource();
            using IDisposable cancelBinding = CommandRunner.BindCancelKey(cts);
            (int? gpu, EngineOptions? options) = PlacementCli.Build(settings, settings.Backend, Modality.Music,
                PlacementCli.TryModelBytes(settings.Model));
            using InferenceEngine engine = CommandRunner.CreateEngine(settings.Backend, gpu, options);
            // Before the fetch: a request the model cannot run must not cost a download.
            engine.Music.Validate(spec, request, scoreOnly: true);
            using Infra.AcquiredModel acquired = Infra.ModelAcquisition.EnsurePresent(spec);
            ScorePlanResult budget = engine.Music.BudgetAsync(acquired.Spec, request, cts.Token).GetAwaiter().GetResult();
            if (settings.Json)
            {
                Infra.ScoreFiles.PrintJson(budget with { Abc = "" }, ScoreJsonContext.Default.ScorePlanResult);
                return 0;
            }
            AnsiConsole.MarkupLine($"score {budget.ScoreTokens} tokens, prefix {budget.PrefixTokens} tokens, "
                + $"left for audio {budget.BudgetTokens} tokens = {budget.BudgetSeconds.ToString("0.0", CultureInfo.InvariantCulture)} s.");
            foreach (string problem in budget.ScoreWarnings ?? [])
            {
                AnsiConsole.MarkupLine($"[yellow]{Markup.Escape(problem)}[/]");
            }
            return 0;
        }
        catch (OperationCanceledException)
        {
            AnsiConsole.MarkupLine("\n[yellow]Cancelled.[/]");
            return 130;
        }
        catch (Exception ex) when (Infra.ScoreFiles.IsRefusal(ex) || ex is NotSupportedException or InvalidOperationException)
        {
            return Infra.ScoreFiles.Refuse(ex);
        }
    }
}
