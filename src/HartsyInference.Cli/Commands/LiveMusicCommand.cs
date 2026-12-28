using System.ComponentModel;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Renders a live music stream to a WAV, with style changes at given times (Magenta RealTime 3).</summary>
public sealed class LiveMusicCommand : Command<LiveMusicCommand.Settings>
{
    /// <summary>Options for <c>hartsy live-music</c>.</summary>
    public sealed class Settings : MemoryPlacementCliSettings
    {
        /// <summary>The first style as text.</summary>
        [CommandArgument(0, "[style]")]
        [Description("The first style, such as \"disco funk\". Empty starts with no style.")]
        public string Style { get; init; } = "";

        /// <summary>Seconds to render.</summary>
        [CommandOption("-s|--seconds")]
        [Description("Seconds to render (default 30).")]
        public double? Seconds { get; init; }

        /// <summary>Style changes, each SECONDS:prompt.</summary>
        [CommandOption("--then")]
        [Description("A style change while it plays, SECONDS:prompt, such as 15:\"a jazz piano trio\". Repeat for more.")]
        public string[] Then { get; init; } = [];

        /// <summary>Model id.</summary>
        [CommandOption("-m|--model")]
        [Description("Model id (magenta-rt3).")]
        public string Model { get; init; } = "magenta-rt3";

        /// <summary>Optional path to the model folder.</summary>
        [CommandOption("--model-path")]
        [Description("The google/magenta-realtime-3 folder, in the repository's layout.")]
        public string? ModelPath { get; init; }

        /// <summary>Seed of the draws.</summary>
        [CommandOption("--seed")]
        [Description("Seed of the draws (default 0).")]
        public int? Seed { get; init; }

        /// <summary>Sampling temperature.</summary>
        [CommandOption("--temperature")]
        [Description("Sampling temperature; 0 is greedy (default 1.0).")]
        public float? Temperature { get; init; }

        /// <summary>Codes kept before each draw.</summary>
        [CommandOption("--top-k")]
        [Description("Codes kept before each draw (default 30).")]
        public int? TopK { get; init; }

        /// <summary>Style guidance.</summary>
        [CommandOption("--style-guidance")]
        [Description("How strongly the style steers the music, -1 to 4 (default 1.4).")]
        public float? StyleGuidance { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Directory to save the WAV to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save the WAV.")]
        public string? Output { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        ParamState parameters;
        int? gpu;
        EngineOptions? options;
        try
        {
            parameters = Parameters(settings);
            (gpu, options) = PlacementCli.Build(settings, settings.Backend);
        }
        catch (ArgumentException ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            return 2;
        }
        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.LiveMusic);
        string label = CommandRunner.ResolveLabel(spec, settings.Model);
        return CommandRunner.Run(Modality.LiveMusic, spec, settings.Style, parameters, settings.Backend, settings.Quiet,
            settings.Output, label, showResponseRule: false, gpu, options);
    }

    /// <summary>The parameter bag of <paramref name="settings"/>; a malformed style change is refused here, before any load.</summary>
    internal static ParamState Parameters(Settings settings)
    {
        if (settings.TextEncoderGpu is not null || settings.VaeGpu is not null || settings.CfgParallelGpu is not null
            || settings.DitShardGpu is not null || settings.LmShardGpu is not null || settings.ContextParallelGpus is { Length: > 0 }
            || settings.Parallel is not null)
            throw new ArgumentException("Live music uses one primary device. Omit parallel and secondary GPU options.");
        ParamState parameters = new(Modality.LiveMusic)
        {
            Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output, Memory = settings.Policy(),
        };
        if (settings.Seconds is double seconds)
        {
            LiveMusicDispatch.CheckSeconds(seconds);
        }
        foreach (string entry in settings.Then)
        {
            LiveMusicDispatch.ParseChange(entry);
        }
        parameters.PutIfSet("seconds", settings.Seconds);
        parameters.PutIfSet("seed", settings.Seed);
        parameters.PutIfSet("temperature", settings.Temperature);
        parameters.PutIfSet("top-k", settings.TopK);
        parameters.PutIfSet("style-guidance", settings.StyleGuidance);
        if (settings.Then.Length > 0)
        {
            parameters.Put("then", string.Join(LiveMusicDispatch.ScheduleSeparator, settings.Then));
        }
        return parameters;
    }
}
