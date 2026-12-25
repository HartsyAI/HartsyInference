using System.Globalization;
using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Dsp.Cleanup;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Audio;

/// <summary>ACE Music V1 Flash: a description and lyrics to a full song, 48 kHz stereo, up to ten minutes. Another architecture than
/// <see cref="AceStepMusicModel">ACE-Step</see>: a looped Qwen3.5 language model writes a plan, a score if asked, and 25 music tokens a second, and a
/// Qwen3.5 flow stage and a spectral decoder render them.</summary>
/// <remarks>The weights are ComfyUI's INT8 ConvRot file, which holds every stage and both tokenizers. A path to a folder with the original release
/// (<c>lm/</c>, <c>dit/</c>, <c>decoder/</c>) loads that in BF16. Licence: ACE Music v1 Flash Community License; a service whose main purpose is
/// making music from users' prompts needs a separate one.</remarks>
internal static class AceFlashMusicModel
{
    /// <summary>The family's id on the command line and in the API.</summary>
    internal const string Id = "acemusicflash";

    private const string Repo = "Comfy-Org/ACE-Music-V1-Flash", Revision = "2af5ac7828712fb1cffb6aece3b57726e5cb9e3d", Category = "music";
    private const string Tag = "[ACE Music Flash]", LanguageModelPrefix = "text_encoders.lm";

    private static readonly AudioModelFile Checkpoint = new("checkpoints/ace_music_v1_flash_int8_convrot.safetensors",
        Sha256: "488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f");

    internal static MusicModelDescriptor Descriptor { get; } = new MusicModelDescriptor
    {
        ManagesOwnWeights = true,
        CacheKey = selector => selector.LocalPath ?? Placed() ?? Repo,
        LoadAsync = (context, selector, cancel) => LoadAsync(context, selector, cancel),
        Stages = Stages,
    };

    /// <summary>What a run reports; the weights follow the time of each stage for a one-minute song in windows on an RTX 3060.</summary>
    internal static IReadOnlyList<(string Name, double Weight)> Stages(MusicRequest request)
    {
        List<(string, double)> stages = [(MusicStageNames.Tokens, 50), (MusicStageNames.Flow, 15), (MusicStageNames.Decode, 15)];
        if (WantsScore(request)) stages.Insert(0, (MusicStageNames.Score, 20));
        if (AudioCleanupSettings.Parse(request.Cleanup) != AudioCleanupLevel.Off) stages.Add((MusicStageNames.Cleanup, 5));
        return stages;
    }

    /// <summary>Passes the pipeline's progress on. The plan is a few lines of text, so it only opens the run's first stage.</summary>
    internal static Action<string, int, int> Reporter(StagedProgress progress, MusicRequest request)
    {
        string first = Stages(request)[0].Name;
        return (stage, done, total) =>
        {
            if (stage == "plan") progress.Report(first, 0, 0);
            else progress.Report(stage, done, total);
        };
    }

    private static bool WantsScore(MusicRequest request) => string.Equals(request.Yue2Cot, "full", StringComparison.OrdinalIgnoreCase);

    private static async Task<IMusicRunner> LoadAsync(MusicLoadContext context, AudioModelSelector selector, CancellationToken cancel)
    {
        if (context.Loras is { Entries.Count: > 0 })
            throw new NotSupportedException("ACE Music V1 Flash does not take LoRAs yet; remove them from the request.");
        if (!string.IsNullOrEmpty(selector.Variant) && !selector.Variant.Equals(Id, StringComparison.OrdinalIgnoreCase) && selector.LocalPath is null)
            throw new NotSupportedException($"ACE Music V1 Flash has no variant '{selector.Variant}'; use '{Id}'.");
        string path = selector.LocalPath is { Length: > 0 } local ? local : Placed() ?? await FetchAsync(cancel).ConfigureAwait(false);
        Logs.Info($"{Tag} loading {path}. Music by {AceFlashPipeline.Attribution}. {AceFlashPipeline.Licence}");
        using LoadScope scope = new();
        (AceFlashPipeline pipeline, IDisposable held) = Directory.Exists(path) ? LoadRelease(path, scope) : LoadComfy(path, context.Backend, scope);
        scope.Commit();
        return new MusicRunner(AceFlashDecoder.SampleRate, (backend, request, progress, ct) => Generate(pipeline, backend, request, progress, ct), pipeline, held);
    }

    private static string? Placed()
    {
        string path = Path.Combine(AudioModelRoot.WeightsDirectory(Category, Id), Path.GetFileName(Checkpoint.Name));
        return File.Exists(path) ? path : null;
    }

    private static async Task<string> FetchAsync(CancellationToken cancel) =>
        (await AudioModelCache.FetchAllAsync(Repo, [Checkpoint], Category, Revision, ct: cancel).ConfigureAwait(false))[Checkpoint.Name];

    /// <summary>Builds the pipeline from ComfyUI's single file. Also returns what the pipeline's weights live in.</summary>
    internal static (AceFlashPipeline Pipeline, IDisposable Held) LoadComfy(string path, IBackend backend, LoadScope scope)
    {
        CheckpointSource source = scope.Add(CheckpointSource.Open(path));
        if (!source.Weights.ContainsKey($"{LanguageModelPrefix}.initial_state.weight")
            || !source.Weights.ContainsKey("model.diffusion_model.target_proj.weight"))
            throw new NotSupportedException($"'{path}' is not an ACE Music V1 Flash checkpoint: expected ComfyUI's single file, "
                + "or a folder with the release's lm, dit and decoder folders.");
        Dictionary<string, Tensor> weights = new(source.Weights, StringComparer.Ordinal);
        QuantizedWeightPolicy.PreparedWeights prepared = scope.Add(QuantizedWeightPolicy.PrepareForBackend(weights, backend, DType.BF16));
        AceFlashLanguageModel writer = scope.Add(AceFlashLanguageModel.Load(weights, LanguageModelPrefix,
            AceFlashLoopWeights.FromComfy(weights, LanguageModelPrefix), Tokenizer("lm")));
        AceFlashPipeline pipeline = scope.Add(AceFlashPipeline.Load(writer, weights, weights, Tokenizer("dit")));
        return (pipeline, new CompositeDisposable(prepared, source));

        ReadOnlySpan<byte> Tokenizer(string stage) => weights.TryGetValue($"text_encoders.ace_{stage}_tokenizer_json", out Tensor? json)
            ? json.AsReadOnlySpan<byte>()
            : throw new InvalidDataException($"'{path}' has no 'text_encoders.ace_{stage}_tokenizer_json'; the ACE Music V1 Flash file is incomplete.");
    }

    private static (AceFlashPipeline Pipeline, IDisposable Held) LoadRelease(string folder, LoadScope scope)
    {
        string lm = Path.Combine(folder, "lm"), dit = Path.Combine(folder, "dit");
        CheckpointSource trunk = Open(lm, "model.safetensors"), loop = Open(lm, "loop", "weights.safetensors"), flow = Open(dit, "weights.safetensors"),
            decoder = Open(folder, "decoder", "weights.safetensors");
        // The release has no start table: upstream draws it from this seed at every load.
        const int positions = AceFlashSongWriter.MaxContext, width = 2048;
        using Tensor noise = TorchCompatibleNoise.Randn(new TensorShape(positions, width), 42);
        foreach (ref float value in noise.AsSpan<float>()) value /= MathF.Sqrt(width);
        Tensor table = scope.Add(noise.CastTo(DType.BF16));
        AceFlashLoopWeights boundary = AceFlashLoopWeights.FromRelease(loop.Weights, table);
        scope.Add(boundary.Scale);
        scope.Add(boundary.Decay);
        AceFlashLanguageModel writer = scope.Add(AceFlashLanguageModel.Load(trunk.Weights, "model.language_model", boundary,
            File.ReadAllBytes(Path.Combine(lm, "tokenizer.json"))));
        AceFlashPipeline pipeline = scope.Add(AceFlashPipeline.Load(writer, flow.Weights, decoder.Weights,
            File.ReadAllBytes(Path.Combine(dit, "tokenizer", "tokenizer.json"))));
        return (pipeline, new CompositeDisposable(boundary.Decay, boundary.Scale, table, decoder, flow, loop, trunk));

        CheckpointSource Open(params string[] path) => scope.Add(CheckpointSource.Open(Path.Combine(path)));
    }

    private static MusicAudio Generate(AceFlashPipeline pipeline, IBackend backend, MusicRequest request, StagedProgress? progress,
        CancellationToken cancel)
    {
        AudioCleanupLevel cleanup = AudioCleanupSettings.Parse(request.Cleanup);
        AceFlashResult result = pipeline.Generate(backend, BuildRequest(request), cleanup, progress is null ? null : Reporter(progress, request), cancel);
        Dictionary<string, string> meta = Describe(result.Song);
        if (result.PatternRemoved is { } removed)
        {
            meta["cleanup"] = cleanup.ToString().ToLowerInvariant();
            meta["cleanupPatternRemoved"] = removed ? "true" : "false";
        }
        return MusicAudio.Stereo(result.Left, result.Right) with { Meta = meta };
    }

    /// <summary>What travels with the audio. The score has the keys that every model with an ABC score uses.</summary>
    internal static Dictionary<string, string> Describe(AceFlashSong song)
    {
        Dictionary<string, string> meta = new(StringComparer.Ordinal)
        {
            ["attribution"] = AceFlashPipeline.Attribution,
            ["plan"] = song.Plan.Text,
            ["plannedSeconds"] = song.Duration.ToString("0.###", CultureInfo.InvariantCulture),
            ["abcTruncated"] = song.ScoreTruncated ? "true" : "false",
        };
        if (song.Score is { Length: > 0 } score) meta["abc"] = score;
        return meta;
    }

    /// <summary>Maps the engine's music request: <see cref="MusicRequest.Genre"/> is the description and <see cref="MusicRequest.Prompt"/> the
    /// lyrics, as for the other song models. The shared sampling fields are the music tokens', the <c>Lm*</c> fields the plan's and the
    /// <c>Yue2Abc*</c> fields the score's, which <see cref="MusicRequest.Yue2Cot"/> <c>full</c> asks for. What the model cannot do is refused by
    /// name; the ranges are <see cref="AceFlashSongRequest.Validate"/>'s, and the inputs no family but another reads are the shared check's.</summary>
    internal static AceFlashSongRequest BuildRequest(MusicRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Genre))
            throw new ArgumentException("ACE Music V1 Flash needs a description of the song in the genre field; "
                + "the prompt holds the lyrics, or [Instrumental].", nameof(request));
        Refuse(request.CfgScale is { } cfg && cfg != 1, "guidance", "leave the guidance scale unset or at 1");
        Refuse(request.InferMethod is { Length: > 0 } method && !method.Equals("midpoint", StringComparison.OrdinalIgnoreCase),
            "another solver than midpoint", "leave the method unset");
        Refuse(!string.IsNullOrWhiteSpace(request.Yue2Abc), "a given ABC score", "remove it; the model writes its own");
        Refuse(request.Yue2AbcMaxTokens is not null, "a token limit for the score", "leave it unset");
        bool score = WantsScore(request);
        Refuse(!score && request.Yue2Cot is { Length: > 0 } mode && !mode.Equals("off", StringComparison.OrdinalIgnoreCase), "that score mode",
            "use full or off");
        Refuse(!score && (request.Yue2AbcTemperature ?? request.Yue2AbcTopP ?? request.Yue2AbcRepetitionPenalty ?? request.Yue2AbcTopK
            ?? request.Yue2AbcPenaltyWindow) is not null, "score settings without the score", "turn the score on with full, or remove them");
        Refuse(!string.IsNullOrWhiteSpace(request.LmNegativePrompt), "a negative prompt", "remove it");
        AceFlashSampling plan = AceFlashSampling.Plan, music = AceFlashSampling.Music;
        return new AceFlashSongRequest
        {
            Caption = request.Genre,
            Lyrics = request.Instrumental ? "[Instrumental]" : request.Prompt,
            Seed = request.Seed ?? 0,
            Duration = request.Duration,
            Bpm = request.Bpm,
            KeyScale = request.KeyScale,
            TimeSignature = request.TimeSignature,
            Language = request.VocalLanguage,
            WriteScore = score,
            Steps = request.InferSteps ?? AceFlashSolver.DefaultSteps,
            Shift = (float)(request.Shift ?? 1),
            WholeSong = request.WholeSong,
            ScoreSampling = Override(AceFlashSampling.Score, request.Yue2AbcTemperature, request.Yue2AbcTopK, request.Yue2AbcTopP,
                request.Yue2AbcRepetitionPenalty) with { PenaltyWindow = request.Yue2AbcPenaltyWindow ?? AceFlashSampling.Score.PenaltyWindow },
            PlanSampling = Override(plan, request.LmTemperature, request.LmTopK, request.LmTopP, null),
            MusicSampling = Override(music, request.Temperature, request.TopK, request.TopP, request.RepetitionPenalty),
        };

        static void Refuse(bool asked, string what, string instead)
        {
            if (asked) throw new NotSupportedException($"ACE Music V1 Flash does not support {what} here; {instead}.");
        }

        static AceFlashSampling Override(AceFlashSampling preset, double? temperature, int? topK, double? topP, double? penalty) => preset with
        {
            Temperature = (float)(temperature ?? preset.Temperature),
            TopK = topK ?? preset.TopK,
            TopP = (float)(topP ?? preset.TopP),
            RepetitionPenalty = (float)(penalty ?? preset.RepetitionPenalty),
        };
    }
}
