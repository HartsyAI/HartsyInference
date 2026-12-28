using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Infra;
using HartsyInference.Cli.Repl;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using Spectre.Console;
using Spectre.Console.Cli;

namespace HartsyInference.Cli;

/// <summary>Entry point for the unified <c>hartsy</c> CLI: registers every per-modality generate command plus the catalog/cache commands.</summary>
/// <remarks>Launches the interactive REPL when run with no arguments other than knob flags.</remarks>
public static class Program
{
    /// <summary>The configured minimum log level, or Warning when unset or unparsable.</summary>
    private static LogLevel ResolveLogLevel() =>
        Enum.TryParse(EngineKnobs.LogLevel.Value, ignoreCase: true, out LogLevel level) ? level : LogLevel.Warning;

    /// <summary>Parses <paramref name="args"/> and dispatches to a command; with no args, shows the banner and usage.</summary>
    public static int Main(string[] args)
    {
        // Isolates a test/harness run's settings from the shared ~/.config/hartsyinference/settings.json --
        // that file is also read by any other HartsyInference process on this machine (including a live
        // SwarmUI engine), so a one-off knob override for a timed A/B must never land there. Must run before
        // ResolveLogLevel() below, which is the first knob read (KnobFile.EnsureLoaded() happens on first read).
        // A flag rather than an environment variable: the engine takes no configuration from the environment
        // (KnobRegistryTests and EnvReadAllowlistTests hold that).
        string? settingsFile = ArgValue(args, "--settings-file");
        if (!string.IsNullOrWhiteSpace(settingsFile))
            KnobFile.ExplicitPath = settingsFile;

        // Warning by default keeps the REPL/one-shot output clean; diagnostics.logLevel exposes the engine's
        // per-phase / per-step diagnostics (D2H sync counts, phase timings) without a rebuild. Re-read after the
        // --set profile is pushed below, since that is where a caller raising it for one run supplies it.
        Logs.MinLevel = ResolveLogLevel();



        // Applied here rather than per command: it must be in force before the engine is constructed, since
        // construction-scoped settings are read while the model loads. The CLI is one run per process, so a
        // process-lifetime scope cannot leak into anyone else's generation.
        IDisposable? knobScope = null;
        try
        {
            KnobProfile? profile = KnobCli.Build(ArgValue(args, "--profile"), ArgValues(args, "--set"));
            if (profile is not null)
            {
                knobScope = profile.Push();
                // The level was resolved before the profile existed, so a --set that raises it only binds here.
                Logs.MinLevel = ResolveLogLevel();
                if (!args.Contains("--json", StringComparer.Ordinal))
                    AnsiConsole.MarkupLine($"[#9aa4af]settings[/] [#2ea5e0]{Markup.Escape(profile.ToString())}[/]");
            }
        }
        catch (ArgumentException ex)
        {
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(ex.Message)}[/]");
            return 1;
        }
        using IDisposable? scopedSettings = knobScope;

        using IDisposable? refused = ModelAcquisition.RefuseAtStart(InteractivePrompt.CanAsk);

        if (StartsRepl(args))
        {
            using ReplSession repl = new ReplSession();
            return repl.Run();
        }

        CommandApp app = new CommandApp();
        app.Configure(config =>
        {
            config.SetApplicationName("hartsy");
            // Refuse an option no command declares instead of collecting it as a "remaining" argument. The default
            // is to accept it silently, which means a typo does not fail — it runs the generation with a DIFFERENT
            // setting than the one asked for and reports success. `--cfgscale 2` (the option is `--cfg`) and
            // `--detect` (it is `--mode detect`) both did exactly that, and the second one produced a confusing
            // failure three layers down, in a model loader complaining about a missing weight.
            config.Settings.StrictParsing = true;
            config.AddCommand<TextCommand>("text")
                .WithDescription("Generate text from a prompt with a local LLM (streams tokens).")
                .WithExample("text", "\"Explain transformers in one sentence.\"", "-m", "qwen3", "--model-path", "/models/qwen3")
                .WithExample("text", "\"Hello\"", "--model-path", "model.gguf", "-b", "cpu");
            config.AddCommand<ImageCommand>("image")
                .WithDescription("Generate an image from a prompt with a diffusion checkpoint (SDXL).")
                .WithExample("image", "\"a fox in snow\"", "--model-path", "sdxl.safetensors", "--steps", "30");
            config.AddCommand<RemovePeopleCommand>("remove-people")
                .WithDescription("Remove the people under a mask with the OneReward people-removal recipe.")
                .WithExample("remove-people", "photo.jpg", "--mask", "people.png", "-o", "out");
            config.AddCommand<TranscribeCommand>("transcribe")
                .WithDescription("Transcribe a WAV file to text with Whisper.")
                .WithExample("transcribe", "speech.wav", "-m", "whisper-base");
            config.AddCommand<SignalCommand>("signal")
                .WithDescription("Encode an EEG recording (.npy, channels x samples) into Universal Brain tokens. Research use, not a medical device; CC-BY-NC-4.0 weights.")
                .WithExample("signal", "eeg.npy", "--sample-rate", "256", "--positions", "positions.npy", "-o", "out");
            config.AddCommand<LiveMusicCommand>("live-music")
                .WithDescription(
                    "Render live text-to-music to a WAV, with style changes while it plays (Magenta RealTime 3; CC-BY-4.0, credit Google).")
                .WithExample("live-music", "\"disco funk\"", "--seconds", "60", "--then", "30:\"a jazz piano trio\"", "-o", "out");
            config.AddCommand<SpeechCommand>("speak")
                .WithDescription("Synthesize speech from text with Piper (saves a WAV).")
                .WithExample("speak", "\"Hello world\"", "-m", "en_US-lessac-medium");
            config.AddCommand<DuplexCommand>("duplex")
                .WithDescription("Answer a recording of the user with a full-duplex speech-to-speech model (Haru-4B).")
                .WithExample("duplex", "user.wav", "-m", "haru:q8", "--reference", "voice.wav", "--tail-seconds", "20", "--stereo");
            config.AddCommand<WakeTrainCommand>("wake-train")
                .WithDescription("Train a new wake word from its text using the engine's own TTS voices.")
                .WithExample("wake-train", "\"hey hartsy\"", "--negative-audio", "~/recordings");
            config.AddCommand<WakeClientCommand>("wake-client")
                .WithDescription("Stream a WAV to the wake-word listener as if it were a voice satellite.")
                .WithExample("wake-client", "speech.wav", "--host", "127.0.0.1", "-p", "10800");
            config.AddCommand<ThreeDCommand>("3d")
                .WithDescription("Generate a 3D mesh (GLB) or Gaussian-splat cloud (PLY) from an image with TripoSR, Hunyuan3D, TRELLIS, or HairDeck (hair cards); or split a scene mesh into per-object GLB meshes with CoLa3D.")
                .WithExample("3d", "photo.png", "-m", "triposr", "--model-path", "/models/triposr");
            config.AddCommand<VisionCommand>("vision")
                .WithDescription("Run CLIP embedding or YOLO detection on an image.")
                .WithExample("vision", "photo.png", "-m", "yolo11", "--model-path", "yolo11n.safetensors");
            config.AddCommand<MusicCommand>("music")
                .WithDescription("Generate music from a prompt with MusicGen (saves a WAV).")
                .WithExample("music", "\"lofi hip hop, mellow piano\"", "--model-path", "musicgen-small.safetensors");
            config.AddCommand<ConvertCommand>("convert")
                .WithDescription("Re-voice audio using a target speaker reference.")
                .WithExample("convert", "source.wav", "-m", "openvoice", "--target", "reference.wav");
            config.AddBranch("memory", memory =>
            {
                memory.SetDescription("Inspect hardware and preview a generation without loading model weights.");
                memory.AddCommand<MemoryPlanCommand>("plan")
                    .WithDescription("Estimate a text, image or video request against the active memory policy.");
                memory.AddCommand<MemoryStatusCommand>("status")
                    .WithAlias("devices")
                    .WithDescription("Report host RAM, commit headroom and CUDA devices.");
            });
            config.AddBranch("settings", settings =>
            {
                settings.SetDescription("Read and change engine settings. They live in one file; 'settings path' prints it.");
                settings.AddCommand<SettingsListCommand>("list")
                    .WithDescription("List every setting with its type, default and scope.")
                    .WithExample("settings", "list");
                settings.AddCommand<SettingsGetCommand>("get")
                    .WithDescription("Show one setting's effective value and which layer supplied it.")
                    .WithExample("settings", "get", "paths.modelsRoot");
                settings.AddCommand<SettingsSetCommand>("set")
                    .WithDescription("Write one setting to the settings file so it survives a restart.")
                    .WithExample("settings", "set", "paths.modelsRoot", "/mnt/models");
                settings.AddCommand<SettingsPathCommand>("path")
                    .WithDescription("Print the settings file this process reads and writes.")
                    .WithExample("settings", "path");
            });
            config.AddBranch("moe", moe =>
            {
                moe.SetDescription("Mixture-of-experts expert packs: quantize a checkpoint's experts, and verify a pack against its source.");
                moe.AddCommand<MoePackCommand>("pack")
                    .WithDescription("Quantize a GGUF checkpoint's routed experts into a pack directory.")
                    .WithExample("moe", "pack", "model.gguf", "-o", "packs/model", "--dtype", "Q4_K");
                moe.AddCommand<MoeVerifyCommand>("verify")
                    .WithDescription("Check a pack's checksums and values against the GGUF it came from.")
                    .WithExample("moe", "verify", "model.gguf", "packs/model");
            });
            config.AddBranch("score", score =>
            {
                score.SetDescription("Two-voice ABC scores: check one, strip its chords, move its vocal melody to the instrumental voice, compare two, or price one in context.");
                score.AddCommand<ScoreValidateCommand>("validate")
                    .WithDescription("Check a score and list every problem with its line and column.")
                    .WithExample("score", "validate", "song.abc");
                score.AddCommand<ScoreStripChordsCommand>("strip-chords")
                    .WithDescription("Remove the chord symbols, leaving every other byte as it was.")
                    .WithExample("score", "strip-chords", "song.abc", "-o", "cover.abc", "--keep-voice", "vocal");
                score.AddCommand<ScoreInstrumentalCommand>("instrumental")
                    .WithDescription("Move the vocal melody to the instrumental voice.")
                    .WithExample("score", "instrumental", "song.abc", "-o", "instrumental.abc", "--overlap", "error");
                score.AddCommand<ScoreCompareCommand>("compare")
                    .WithDescription("Check that an edit kept the melody and meter; exit code 1 when it did not.")
                    .WithExample("score", "compare", "song.abc", "edited.abc", "--voice", "ins");
                score.AddCommand<ScoreBudgetCommand>("budget")
                    .WithDescription("Report how much audio the model's context leaves behind a score and the prompt.")
                    .WithExample("score", "budget", "song.abc", "-m", "yue2", "--lyrics", "[verse] ...", "-d", "60");
            });
            config.AddBranch("fx", fx =>
            {
                fx.SetDescription("Audio effects: stem separation (Demucs, DeFormer) and speech enhancement (Resemble-Enhance).");
                fx.AddCommand<FxSeparateCommand>("separate")
                    .WithDescription("Split a mix into stems (saves one WAV per stem).")
                    .WithExample("fx", "separate", "mix.wav", "-m", "demucs");
                fx.AddCommand<FxEnhanceCommand>("enhance")
                    .WithDescription("Denoise and enhance a recording with Resemble-Enhance (saves a WAV).")
                    .WithExample("fx", "enhance", "noisy.wav");
            });
            config.AddCommand<VideoCommand>("video")
                .WithDescription("Generate a video (frame sequence) from a prompt with any registered video family (CUDA).")
                .WithExample("video", "a cat walking through a sunlit garden", "-m", "ltx-video")
                .WithExample("video", "--preset", "h3-splat-orbit", "--init-image", "subject.png", "-m", "minimax-h3");
            config.AddCommand<DuoCommand>("duo")
                .WithDescription("Run a scripted Duo conversation offline: timestamped user turns in, the avatar's reply video and audio out.")
                .WithExample("duo", "script-folder", "--model-path", "/models/Duo-1.2-causal-base", "--intent-quant", "q6_k",
                    "--intent-quant-cache", "/scratch/intent-q6_k.gguf")
                .WithExample("duo", "script-folder", "--model-path", "/models/Duo-1.2-causal-base", "--gpu", "1", "--intent-devices", "cuda:0");
            config.AddCommand<RestoreCommand>("restore")
                .WithDescription("Restore a degraded video or image with SeedVR2 (upscale, deartifact, denoise).")
                .WithExample("restore", "old_clip.mp4", "-m", "seedvr2-3b");
            config.AddCommand<WorldCommand>("world")
                .WithDescription("Roll out an Oasis world model from a first-frame image (canned action plan).");
            config.AddCommand<PreviewCommand>("preview")
                .WithDescription("Display an image (PNG/BMP) inline in the terminal.")
                .WithExample("preview", "output/a-fox-in-snow-0001.png");
            config.AddCommand<ListCommand>("list")
                .WithDescription("List models in the catalog, optionally filtered by modality.")
                .WithExample("list", "image")
                .WithExample("list", "--verified");
            config.AddCommand<ModelsCommand>("models")
                .WithDescription("Show models downloaded into the local cache.");
            config.AddCommand<PullCommand>("pull")
                .WithDescription("Download a model from HuggingFace (or register a local path) into the cache.")
                .WithExample("pull", "stabilityai/stable-diffusion-xl-base-1.0");
            config.AddCommand<InspectCommand>("inspect")
                .WithDescription("Inspect a checkpoint header and resolve its execution profile without loading weights.")
                .WithExample("inspect", "--modality", "video", "--model-path", "/models/h3.safetensors", "--json");
            config.AddCommand<QuantizeCommand>("quantize")
                .WithDescription("Write a quantized GGUF copy of a checkpoint. Offline — the engine never quantizes at load.")
                .WithExample("quantize", "--model-path", "/models/flux2-klein.safetensors", "-o", "/models/klein-Q8_0.gguf", "--quant", "Q8_0");
            config.AddCommand<MergeCommand>("merge")
                .WithDescription("Merge sharded safetensors (a folder, an index.json or one file) into one .safetensors file, streaming tensor by tensor.")
                .WithExample("merge", "/models/IrisZ/Iris-Z-small/transformer-*.safetensors", "-o", "/models/IrisZ/Iris-Z-small-merged.safetensors", "--model", "iris-z-small");
        });

        // Without this the run always fails: StrictParsing above refuses any option no command declares, and no
        // command declares --profile/--set/--settings-file because they are read here, before the parser exists. They have to be
        // taken out of what the parser sees or every invocation that uses one dies on "Unexpected option 'set'".
        return app.Run(WithoutKnobArgs(args));
    }

    /// <summary>True when <paramref name="args"/> name no command: nothing, or knob flags alone (<c>--set</c>, <c>--profile</c>, <c>--settings-file</c>), so one process can
    /// run several generations under the same settings.</summary>
    internal static bool StartsRepl(string[] args) => WithoutKnobArgs(args).Length == 0;

    /// <summary>Drops each <c>--profile</c>/<c>--set</c>/<c>--settings-file</c> flag and the value that follows it, leaving the command line the parser should see.</summary>
    /// <remarks>A trailing flag with no value is left in place on purpose: <see cref="ArgValues"/> cannot have read
    /// it, so silently swallowing it here would run the generation while ignoring what the operator asked for —
    /// the same failure mode <c>StrictParsing</c> exists to prevent. The parser rejects it by name instead.
    /// <para>Both names are stripped wherever they appear, not only ahead of the subcommand, because
    /// <see cref="ArgValues"/> reads them the same way. No command declares an option by either name today; one
    /// that did would have its value removed before the parser saw it.</para></remarks>
    internal static string[] WithoutKnobArgs(string[] args)
    {
        List<string> kept = new List<string>(args.Length);
        for (int i = 0; i < args.Length; i++)
        {
            bool isKnobFlag = string.Equals(args[i], "--profile", StringComparison.Ordinal)
                || string.Equals(args[i], "--set", StringComparison.Ordinal)
                || string.Equals(args[i], "--settings-file", StringComparison.Ordinal);
            if (isKnobFlag && i + 1 < args.Length)
            {
                i++;
                continue;
            }
            kept.Add(args[i]);
        }
        return [.. kept];
    }

    /// <summary>Last value of a repeated <c>--flag value</c> pair, or null when absent.</summary>
    private static string? ArgValue(string[] args, string flag)
    {
        for (int i = args.Length - 2; i >= 0; i--)
        {
            if (string.Equals(args[i], flag, StringComparison.Ordinal))
            {
                return args[i + 1];
            }
        }
        return null;
    }

    /// <summary>Every value of a repeated <c>--flag value</c> pair, in order.</summary>
    private static string[] ArgValues(string[] args, string flag)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.Ordinal))
            {
                values.Add(args[i + 1]);
            }
        }
        return [.. values];
    }

}
