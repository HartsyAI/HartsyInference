using System.ComponentModel;
using System.Globalization;
using HartsyInference.Cli.Infra;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Encodes an EEG recording into Universal Brain tokens (research use, not a medical device).</summary>
public sealed class SignalCommand : Command<SignalCommand.Settings>
{
    /// <summary>Options for <c>hartsy signal</c>.</summary>
    public sealed class Settings : CommandSettings
    {
        /// <summary>The recording: a float32 or float64 <c>.npy</c> of shape channels x samples.</summary>
        [CommandArgument(0, "<recording>")]
        [Description("Recording as a .npy of shape channels x samples (volts).")]
        public string Recording { get; init; } = "";

        /// <summary>Samples per second of the recording.</summary>
        [CommandOption("--sample-rate")]
        [Description("Sampling rate of the recording in Hz.")]
        public double SampleRate { get; init; }

        /// <summary>Channel positions as a .npy of shape channels x 3 in MNI305 metres.</summary>
        [CommandOption("--positions")]
        [Description("Channel positions: a .npy of shape channels x 3 in MNI305 metres. Without it every channel uses the learned unknown-position embedding.")]
        public string? Positions { get; init; }

        /// <summary>Recording device.</summary>
        [CommandOption("--device")]
        [Description("Recording device: eeg. meg, ieeg, fmri and fnirs are refused.")]
        public string Device { get; init; } = "eeg";

        /// <summary>Model id.</summary>
        [CommandOption("-m|--model")]
        [Description("Model id (universal-brain-base).")]
        public string Model { get; init; } = "universal-brain-base";

        /// <summary>Optional path to the model folder or model.safetensors.</summary>
        [CommandOption("--model-path")]
        [Description("Folder holding model.safetensors, or the file itself.")]
        public string? ModelPath { get; init; }

        /// <summary>Seconds per window.</summary>
        [CommandOption("--window")]
        [Description("Seconds per window (default 8).")]
        public double? Window { get; init; }

        /// <summary>Seconds between window starts.</summary>
        [CommandOption("--hop")]
        [Description("Seconds between window starts (default: the window length).")]
        public double? Hop { get; init; }

        /// <summary>Skip the release's filtering, resampling and scaling.</summary>
        [CommandOption("--no-preprocess")]
        [Description("Take the recording as already filtered, at 200 Hz and robust-scaled.")]
        public bool NoPreprocess { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Directory to save the tokens to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save the tokens (.npy, with the register tokens beside them).")]
        public string? Output { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Recording, "A recording file path is required.", out int exitCode))
            return exitCode;
        if (settings.SampleRate <= 0)
        {
            AnsiConsole.MarkupLine("[red]--sample-rate is required and must be positive.[/]");
            return 2;
        }

        ParamState parameters = new ParamState(Modality.Signal) { Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output };
        parameters.Put("sample-rate", settings.SampleRate.ToString("R", CultureInfo.InvariantCulture));
        parameters.Put("device", settings.Device);
        parameters.Put("preprocess", settings.NoPreprocess ? "false" : "true");
        parameters.PutIfSet("positions", settings.Positions);
        parameters.PutIfSet("window", settings.Window);
        parameters.PutIfSet("hop", settings.Hop);

        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Signal);
        string label = CommandRunner.ResolveLabel(spec, settings.Model);

        return CommandRunner.Run(Modality.Signal, spec, settings.Recording, parameters, settings.Backend, settings.Quiet,
            settings.Output, label, showResponseRule: false);
    }
}
