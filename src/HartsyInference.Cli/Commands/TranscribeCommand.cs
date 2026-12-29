using System.ComponentModel;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Transcribes a WAV file to text with Whisper (downloaded and cached on first use), or music into an ABC score with SheetSage2 (name.abc, name.melody.abc).</summary>
public sealed class TranscribeCommand : Command<TranscribeCommand.Settings>
{
    /// <summary>Options for <c>hartsy transcribe</c>.</summary>
    public sealed class Settings : DeviceMemoryCliSettings
    {
        /// <summary>Path to the WAV file to transcribe.</summary>
        [CommandArgument(0, "<audio>")]
        [Description("Path to a WAV file (auto-resampled to 16 kHz mono).")]
        public string Audio { get; init; } = "";

        /// <summary>Transcription model id, optionally with a variant (e.g. whisper:tiny, moonshine:base), or an HF repo.</summary>
        [CommandOption("-m|--model")]
        [Description("Model, optionally 'id:variant' (e.g. whisper:tiny, whisper:small.en, whisper:large-v3, moonshine:base, coheretranscribe, coheretranscribe:nano), or any HF repo id. Cohere Transcribe takes 14 languages; '--language auto' lets it detect the language, and --translate is refused.")]
        public string Model { get; init; } = "whisper";

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Two-letter source language code.</summary>
        [CommandOption("-l|--language")]
        [Description("Source language (two-letter code).")]
        public string Language { get; init; } = "en";

        /// <summary>Translate to English instead of transcribing.</summary>
        [CommandOption("-t|--translate")]
        [Description("Translate speech to English with multilingual Whisper. Moonshine, Kyutai STT and Cohere Transcribe reject translation.")]
        public bool Translate { get; init; }

        /// <summary>Emit segment timestamps.</summary>
        [CommandOption("--timestamps")]
        [Description("Include segment timestamps (a start and end per word on Whisper and Cohere Transcribe).")]
        public bool Timestamps { get; init; }

        /// <summary>The words spoken, when already known.</summary>
        [CommandOption("--align-text")]
        [Description("With --timestamps: time this known text (lyrics, a script) instead of transcribing; '@file.txt' reads it from a file. The clip must fit one chunk (35 s for Cohere Transcribe; one window for Whisper), and the text is assumed to be in the audio.")]
        public string? AlignText { get; init; }

        /// <summary>Directory to save the transcript to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save the transcript (.txt).")]
        public string? Output { get; init; }

        /// <summary>Print the whole score result as JSON.</summary>
        [CommandOption("--json")]
        [Description("SheetSage2: print the whole score result (both scores, seconds, window count, whether it was cut) as JSON; the scores are still written as name.abc and name.melody.abc.")]
        public bool Json { get; init; }

        /// <summary>Suppress progress output; print only the transcript.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress; print only the transcript.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        if (!CommandRunner.RequireNonEmpty(settings.Audio, "An audio file path is required.", out int exitCode))
            return exitCode;

        ParamState parameters = new ParamState(Modality.Transcribe) { Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output };
        parameters.Put("language", settings.Language);
        parameters.Put("translate", settings.Translate ? "true" : "false");
        parameters.Put("timestamps", settings.Timestamps || !string.IsNullOrWhiteSpace(settings.AlignText) ? "true" : "false");
        if (!string.IsNullOrWhiteSpace(settings.AlignText))
        {
            parameters.Put("align-text", settings.AlignText);
        }
        parameters.Put("json", settings.Json ? "true" : "false");

        // Transcribe models are HF repo ids resolved by the handler, not local paths.
        ModelSpec spec = new ModelSpec { Requested = settings.Model, Modality = Modality.Transcribe, Catalog = ModelCatalog.Find(settings.Model) };

        MemoryPolicy memory = settings.DevicePolicy();
        return CommandRunner.Run(Modality.Transcribe, spec, settings.Audio, parameters, settings.Backend, settings.Quiet,
            settings.Output, settings.Model, showResponseRule: false,
            engineOptions: memory == new MemoryPolicy() ? null : new EngineOptions { Memory = memory });
    }
}
