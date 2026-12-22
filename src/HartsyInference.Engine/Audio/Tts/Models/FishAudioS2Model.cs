using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.FishAudio;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>Fish Audio S2 Pro (<c>fishaudio/s2-pro</c>) — a Dual-AR text-to-speech model (36-layer Qwen3-style slow
/// transformer plus a 4-layer fast transformer over 10 codebooks) decoded by the ModifiedDAC codec to 44.1 kHz mono.
/// Inline <c>[tag]</c> controls and <c>&lt;|speaker:N|&gt;</c> turns pass through in the text. A reference clip plus its
/// exact transcript clones the voice (the clip is encoded to codes by the ModifiedDAC encoder and carried in the system
/// turn). The weights ship under the Fish Audio Research License (non-commercial).</summary>
internal static class FishAudioS2Model
{
    private const string Repo = "fishaudio/s2-pro";
    private const string TokenizerFile = "tokenizer.json";
    private const string CodecFile = "codec.pth";
    private static readonly string[] WeightPrefixes = ["text_model.", "audio_decoder."];

    private static string ResolveRepo(string variant) =>
        (variant ?? string.Empty).Contains('/', StringComparison.Ordinal) ? variant! : Repo;

    internal static bool UsesEmbeddedTokenizer(string repo) =>
        repo == Repo && EmbeddedTokenizerResources.HasQwen3TokenizerJson;

    internal static TtsModelDescriptor Descriptor { get; } = new TtsModelDescriptor
    {
        ResolveRepo = ResolveRepo,
        ResolveFiles = async (variant, cancel) =>
        {
            string repo = ResolveRepo(variant);
            // Companions first, the weights last: the weights are the artifact that marks the model installed.
            List<AudioModelFile> files = [];
            if (!UsesEmbeddedTokenizer(repo)) files.Add(new(TokenizerFile));
            files.Add(new(CodecFile));
            files.AddRange(await AudioCheckpoints.ResolveCheckpointFilesAsync(repo, "tts", cancel, WeightPrefixes).ConfigureAwait(false));
            return files;
        },
        LoadAsync = async (_, variant, cancel) =>
        {
            string repo = ResolveRepo(variant);
            GgufTokenizer tokenizer;
            if (UsesEmbeddedTokenizer(repo))
            {
                tokenizer = HfTokenizerJson.LoadFishAudioS2();
            }
            else
            {
                string path = await AudioModelCache.GetAsync(repo, TokenizerFile, category: "tts", ct: cancel).ConfigureAwait(false);
                using FileStream json = File.OpenRead(path);
                tokenizer = HfTokenizerJson.LoadByteLevelBpe(json);
            }
            string codecPath = await AudioModelCache.GetAsync(repo, CodecFile, category: "tts", ct: cancel).ConfigureAwait(false);
            (IReadOnlyDictionary<string, Tensor> model, IDisposable[] modelLoaders) =
                await AudioCheckpoints.LoadAsync(repo, "tts", cancel, WeightPrefixes).ConfigureAwait(false);

            AnyFormatCheckpointLoader codecLoader = new();
            codecLoader.Load(codecPath);
            Dictionary<string, Tensor> codec = codecLoader.GetAllTensors();

            FishAudioS2Pipeline pipeline = new(FishAudioS2Config.S2Pro, ModifiedDacConfig.S2,
                text => tokenizer.Encode(text, addSpecial: true));
            pipeline.LoadWeights(model, codec);
            Logs.Info($"[Audio][FishAudioS2] Loaded {repo} (Dual-AR 4B + ModifiedDAC, 44.1 kHz).");

            IDisposable?[] keep = [pipeline, codecLoader, .. modelLoaders];
            return new TtsRunner(pipeline.SampleRate, (backend, job) => Synthesize(pipeline, backend, job), keep);
        },
    };

    private static float[] Synthesize(FishAudioS2Pipeline pipeline, IBackend backend, TtsJob job)
    {
        int[,]? referenceCodes = null;
        if (job.Reference is not null && job.Reference.Data.Length > 0)
        {
            if (string.IsNullOrWhiteSpace(job.RefText))
            {
                throw new ArgumentException(
                    "Fish Audio S2 voice cloning needs the exact transcript of the reference clip (the request's reference text).");
            }
            float[] clip = AudioClipCodec.DecodeMono(job.Reference, pipeline.SampleRate);
            referenceCodes = pipeline.EncodeReference(backend, clip);
        }
        return pipeline.Synthesize(backend, new FishAudioS2Pipeline.Request
        {
            Text = job.Text,
            ReferenceCodes = referenceCodes,
            ReferenceText = job.RefText,
            Temperature = job.Temperature is { } t ? (float)t : null,
            TopP = job.TopP is { } p ? (float)p : null,
            TopK = job.TopK,
            MaxFrames = job.MaxTokens,
            Seed = job.Seed,
            Cancel = job.Cancel,
        });
    }
}
