using System.ComponentModel;
using System.Globalization;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Cli.Infra;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Generates music from a text prompt with MusicGen, saving a WAV.</summary>
public sealed class MusicCommand : Command<MusicCommand.Settings>
{
    /// <summary>Options for <c>hartsy music</c>; inherits placement options so multi-GPU layer splits (<c>--lm-shard-gpu</c>) work from the CLI.</summary>
    public sealed class Settings : MemoryPlacementCliSettings
    {
        /// <summary>The music description.</summary>
        [CommandArgument(0, "[prompt]")]
        [Description("The music description (e.g. \"upbeat electronic dance music\"); for the song models the lyrics. May be left out with --instrumental.")]
        public string Prompt { get; init; } = "";

        /// <summary>Model id, optionally with a variant (e.g. acestep:turbo, yue:en-cot).</summary>
        [CommandOption("-m|--model")]
        [Description("Model: musicgen, audiogen, acestep, acemusicflash, yue, yue2, groovamusic, stableaudio, stable-audio-open-1.0, heartmula, minimaxmusic3 (optionally 'id:variant', e.g. acestep:turbo). Empty uses musicgen. acemusicflash is ACE Music V1 Flash by "
            + AceFlashPipeline.Attribution + ". " + AceFlashPipeline.Licence)]
        public string Model { get; init; } = "musicgen";

        /// <summary>Optional override to a local checkpoint.</summary>
        [CommandOption("--model-path")]
        [Description("Optional local checkpoint override. GroovaMusic uses local academic research weights only (groova/model.safetensors).")]
        public string? ModelPath { get; init; }

        /// <summary>Compute backend selector.</summary>
        [CommandOption("-b|--backend")]
        [Description("Backend: auto, cpu, cuda, or vulkan.")]
        public string Backend { get; init; } = "auto";

        /// <summary>Genre/style tags, separate from the prompt (which YuE reads as LYRICS).</summary>
        [CommandOption("-g|--genre")]
        [Description("Genre/style tags (ACE-Step style prompt; YuE/YuE2 genre tags, e.g. \"uplifting pop female vocal electronic\"). For YuE, YuE2, MiniMax and ACE Music V1 Flash the PROMPT is the lyrics (use [[verse]]/[[chorus]] markers, or [[Instrumental]] for ACE Music) and this carries the style.")]
        public string Genre { get; init; } = "";

        /// <summary>Duration in seconds; unset uses the model's recipe duration.</summary>
        [CommandOption("-d|--duration")]
        [Description("Duration in seconds (default: the model's recipe duration, e.g. 120 for ACE-Step 1.5; ACE Music V1 Flash chooses the length itself).")]
        public int? Duration { get; init; }

        /// <summary>RNG seed; &lt; 0 uses 0.</summary>
        [CommandOption("--seed")]
        [Description("RNG seed (default 0; with --from-stages, the bundle's own seed).")]
        public int? Seed { get; init; }

        /// <summary>Directory to save the WAV to.</summary>
        [CommandOption("-o|--output")]
        [Description("Directory to save the WAV (defaults to the output root).")]
        public string? Output { get; init; }

        /// <summary>Sampler/solver knobs. Left unset, each model applies its own release default.</summary>
        [CommandOption("--steps")]
        [Description("Denoiser/solver steps (YuE2: acoustic ODE steps, default 32).")]
        public int? Steps { get; init; }

        [CommandOption("--cfg-scale")]
        [Description("Classifier-free guidance scale.")]
        public double? CfgScale { get; init; }

        [CommandOption("--temperature")]
        [Description("Sampling temperature (YuE2: the semantic pass; the score planner has its own --abc-temperature).")]
        public double? Temperature { get; init; }

        [CommandOption("--top-k")]
        [Description("Top-k sampling cutoff.")]
        public int? TopK { get; init; }

        [CommandOption("--top-p")]
        [Description("Nucleus sampling threshold.")]
        public double? TopP { get; init; }

        [CommandOption("--repetition-penalty")]
        [Description("Repetition penalty.")]
        public double? RepetitionPenalty { get; init; }

        [CommandOption("--bpm")]
        [Description("Tempo in beats per minute (ACE-Step, ACE Music V1 Flash).")]
        public int? Bpm { get; init; }

        [CommandOption("--key")]
        [Description("Key and scale, such as \"F# minor\" (ACE-Step, ACE Music V1 Flash).")]
        public string Key { get; init; } = "";

        [CommandOption("--time-signature")]
        [Description("Beats in a bar, such as 4 (ACE-Step, ACE Music V1 Flash).")]
        public string TimeSignature { get; init; } = "";

        [CommandOption("--language")]
        [Description("Language code of the lyrics, such as en (ACE-Step, ACE Music V1 Flash).")]
        public string Language { get; init; } = "";

        [CommandOption("--whole-song")]
        [Description("Render the song in one piece instead of in overlapping windows (ACE Music V1 Flash); memory grows with the length.")]
        public bool WholeSong { get; init; }

        [CommandOption("--cleanup")]
        [Description("Clean the finished audio (ACE Music V1 Flash): off (default), buzz (the decoder's repeating pattern), "
            + "light or strong (also hiss in quiet moments; this part is unproven and can darken soft treble).")]
        public string Cleanup { get; init; } = "";

        /// <summary>The symbolic planning stage.</summary>
        [CommandOption("--cot")]
        [Description("The score written before the music: full, or off (straight to audio). YuE2 starts from full and also takes melody (melody only, best for covers); ACE Music V1 Flash starts from off.")]
        public string Cot { get; init; } = "";

        [CommandOption("--abc")]
        [Description("YuE2: an ABC score to render verbatim, skipping the planning pass. Accepts a file path or inline notation.")]
        public string Abc { get; init; } = "";

        [CommandOption("--abc-temperature")]
        [Description("YuE2 score planner temperature (default 0.7 — far cooler than the semantic pass).")]
        public double? AbcTemperature { get; init; }

        [CommandOption("--abc-top-p")]
        [Description("YuE2 score planner nucleus threshold (default 0.9).")]
        public double? AbcTopP { get; init; }

        [CommandOption("--abc-top-k")]
        [Description("YuE2 score planner top-k (default 30).")]
        public int? AbcTopK { get; init; }

        [CommandOption("--abc-repetition-penalty")]
        [Description("YuE2 score planner repetition penalty (default 1.005 — a score repeats by design).")]
        public double? AbcRepetitionPenalty { get; init; }

        [CommandOption("--abc-max-tokens")]
        [Description("YuE2 score planner token budget (default 4096).")]
        public int? AbcMaxTokens { get; init; }

        [CommandOption("--penalty-window")]
        [Description("YuE2: how many recent tokens the semantic repetition penalty counts over (default 50).")]
        public int? PenaltyWindow { get; init; }

        [CommandOption("--min-tokens")]
        [Description("YuE2: tokens the semantic pass must emit before it may stop (default 200).")]
        public int? MinTokens { get; init; }

        [CommandOption("--score-only")]
        [Description("YuE2: write the ABC score and stop, without rendering audio. Seconds rather than minutes — edit the score, then pass it back with --abc. "
            + "With --cover it writes the score transcribed from the recording (melody only, or with its chords with --keep-harmony) and loads no music model; with --instrumental, the instrumental version of the score.")]
        public bool ScoreOnly { get; init; }

        /// <summary>A recording to cover.</summary>
        [CommandOption("--cover")]
        [Description("YuE2: a recording to cover. It is transcribed into a melody score on the GPU, then rendered in the style of --genre with your lyrics; --duration sets the length as for any song. "
            + "Not with --abc. The transcriber needs a GPU and leaves it before the music model loads.")]
        public string Cover { get; init; } = "";

        /// <summary>Keep the recording's chords in a cover.</summary>
        [CommandOption("--keep-harmony")]
        [Description("YuE2 with --cover: keep the chords of the recording (full planning) instead of the melody alone. Without --cover it is ignored.")]
        public bool KeepHarmony { get; init; }

        /// <summary>No singing.</summary>
        [CommandOption("--instrumental")]
        [Description("A song with no singing. YuE2 moves the vocal melody of its score (the --abc score, the --cover transcription, or one the model plans first) to the instrumental voice and sends only the section tags as lyrics. "
            + "ACE-Step, ACE Music V1 Flash and MiniMax Music 3 send the lyrics [[Instrumental]]; other models refuse it.")]
        public bool Instrumental { get; init; }

        /// <summary>Save what each stage produced beside the song.</summary>
        [CommandOption("--save-stages [FILE]")]
        [Description("YuE2: also save what each stage made (the score and its token ids, the semantic tokens, the latents) as one file, to FILE or beside the WAV as .stages.safetensors. "
            + "Continue from it later with --from-stages. It holds the request as it ran, the checkpoint's file name and size, and no folders.")]
        public FlagValue<string> SaveStages { get; init; } = new();

        /// <summary>A saved bundle to continue from.</summary>
        [CommandOption("--from-stages")]
        [Description("YuE2: continue the song in a stage bundle saved with --save-stages, instead of starting over. Starts at the stage after the last one the bundle holds (see --stage). "
            + "What you leave out is taken from the bundle, including its seed; what you give is applied where the stage reads it and reported where it does not.")]
        public string? FromStages { get; init; }

        /// <summary>The stage a resume starts at.</summary>
        [CommandOption("--stage")]
        [Description("YuE2 with --from-stages: the stage to run again from: semantic (everything after the score), acoustic (new noise or steps) or decode (another decoder or WAV format).")]
        public string? Stage { get; init; }

        /// <summary>The VAE decoder.</summary>
        [CommandOption("--vae")]
        [Description("YuE2: the decoder that turns latents into audio: standard (the checkpoint's own, the default), legacy (YuE2-Vae-legacy, fetched on first use, CC BY-NC 4.0), or the path of a decoder file with the same tensors.")]
        public string? Vae { get; init; }

        /// <summary>A file of songs to make with one loaded model.</summary>
        [CommandOption("--batch")]
        [Description("A JSON Lines file: one song per line, the request's own field names (prompt, genre, seed, duration, ...) plus optional id and output. The other options are the defaults of every line. "
            + "Every line is checked first, one model is loaded for all of them, a failing song does not stop the rest, and results.jsonl in the output folder says what each did.")]
        public string? Batch { get; init; }

        /// <summary>Skip songs a previous batch finished.</summary>
        [CommandOption("--skip-done")]
        [Description("With --batch: skip a song whose id results.jsonl already lists as done and whose WAV is still there. Without it every line runs again.")]
        public bool SkipDone { get; init; }

        /// <summary>Sample format of the saved WAV.</summary>
        [CommandOption("--wav-format")]
        [Description("Sample format of the WAV: pcm16 (default), pcm24 or float32.")]
        public string WavFormat { get; init; } = "";

        /// <summary>LoRAs merged into the model; only the families that read them accept any.</summary>
        [CommandOption("--lora")]
        [Description("LoRA to merge, by name or path; repeat for more. YuE2 (native or ComfyUI file) and MiniMax Music 3 only. An int8 build keeps its weights and carries the LoRA beside them.")]
        public string[]? Loras { get; init; }

        /// <summary>Per-LoRA strengths, positionally matched to --lora; missing entries default to 1.0.</summary>
        [CommandOption("--lora-weight")]
        [Description("Strength for the same-position --lora (default 1.0). 0 loads the plain model.")]
        public double[]? LoraWeights { get; init; }

        /// <summary>Suppress progress output.</summary>
        [CommandOption("-q|--quiet")]
        [Description("Suppress progress output.")]
        public bool Quiet { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        int exitCode = 0;
        // An instrumental song needs no lyrics, and its style has a default of its own.
        // A batch carries its prompts in the file, and a resume takes the one in its bundle.
        bool needsPrompt = !settings.Instrumental && settings.Batch is null && settings.FromStages is null;
        if (needsPrompt && !CommandRunner.RequireNonEmpty(settings.Prompt, "A prompt is required.", out exitCode))
            return exitCode;

        // --model-path is an override for a local checkpoint (or a user-placed ACE-Step/YuE folder); it is NOT
        // required — every catalog music model (musicgen, audiogen, acestep, yue, stableaudio, heartmula)
        // self-downloads through the engine's audio cache, same as the speech/transcribe commands.
        ParamState parameters = BuildParameters(settings);

        ModelSpec spec = ModelResolver.Resolve(settings.Model, settings.ModelPath, Modality.Music);
        string label = CommandRunner.ResolveLabel(spec, settings.Model);

        (int? gpu, EngineOptions? engineOptions) = PlacementCli.Build(settings, settings.Backend,
            HartsyInference.Engine.Modality.Music, PlacementCli.TryModelBytes(settings.Model));
        if (settings.Batch is not null)
        {
            return MusicBatch.Run(settings.Batch.Trim().Trim('"'), settings, parameters, spec, label, gpu, engineOptions);
        }
        return CommandRunner.Run(Modality.Music, spec, settings.Prompt ?? "", parameters, settings.Backend, settings.Quiet,
            settings.Output, label, showResponseRule: false, gpu, engineOptions);
    }

    /// <summary>The parameters a music command sends to the engine, built from its settings. Internal so a test can check the flag mapping.</summary>
    internal static ParamState BuildParameters(Settings settings)
    {
        ParamState parameters = new(Modality.Music)
        {
            Backend = settings.Backend, Model = settings.Model, OutputDir = settings.Output, Memory = settings.Policy(),
        };
        PutIfSet(parameters, "duration", settings.Duration);
        PutIfSet(parameters, "seed", settings.Seed);
        parameters.Put("genre", settings.Genre);
        PutIfSet(parameters, "steps", settings.Steps);
        PutIfSet(parameters, "cfg-scale", settings.CfgScale);
        PutIfSet(parameters, "temperature", settings.Temperature);
        PutIfSet(parameters, "top-k", settings.TopK);
        PutIfSet(parameters, "top-p", settings.TopP);
        PutIfSet(parameters, "repetition-penalty", settings.RepetitionPenalty);
        PutIfSet(parameters, "bpm", settings.Bpm);
        parameters.Put("key", settings.Key);
        parameters.Put("time-signature", settings.TimeSignature);
        parameters.Put("language", settings.Language);
        parameters.Put("whole-song", settings.WholeSong ? "true" : "false");
        parameters.Put("cleanup", settings.Cleanup);
        parameters.Put("cot", settings.Cot);
        // An --abc that names a readable file is the score itself; anything else is inline notation.
        parameters.Put("abc", settings.Abc.Length > 0 && File.Exists(settings.Abc) ? File.ReadAllText(settings.Abc) : settings.Abc);
        PutIfSet(parameters, "abc-temperature", settings.AbcTemperature);
        PutIfSet(parameters, "abc-top-p", settings.AbcTopP);
        PutIfSet(parameters, "abc-top-k", settings.AbcTopK);
        PutIfSet(parameters, "abc-repetition-penalty", settings.AbcRepetitionPenalty);
        PutIfSet(parameters, "abc-max-tokens", settings.AbcMaxTokens);
        PutIfSet(parameters, "penalty-window", settings.PenaltyWindow);
        PutIfSet(parameters, "min-tokens", settings.MinTokens);
        parameters.Put("score-only", settings.ScoreOnly ? "true" : "false");
        parameters.Put("cover", settings.Cover);
        parameters.Put("keep-harmony", settings.KeepHarmony ? "true" : "false");
        parameters.Put("instrumental", settings.Instrumental ? "true" : "false");
        parameters.Put("wav-format", settings.WavFormat);
        parameters.PutLoras(settings.Loras, settings.LoraWeights);
        if (settings.SaveStages.IsSet)
        {
            parameters.Put("save-stages", "true");
            parameters.Put("save-stages-file", settings.SaveStages.Value ?? "");
        }
        parameters.Put("from-stages", settings.FromStages ?? "");
        parameters.Put("stage", settings.Stage ?? "");
        parameters.Put("vae", settings.Vae ?? "");
        return parameters;
    }

    /// <summary>Writes an optional flag only when the user actually passed it, so an unset knob stays null in the
    /// request and the model keeps its own default.</summary>
    private static void PutIfSet(ParamState parameters, string key, int? value)
    {
        if (value is { } set) parameters.Put(key, set.ToString(CultureInfo.InvariantCulture));
    }

    private static void PutIfSet(ParamState parameters, string key, double? value)
    {
        if (value is { } set) parameters.Put(key, set.ToString(CultureInfo.InvariantCulture));
    }
}
