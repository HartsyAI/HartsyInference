using System.IO.Compression;
using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Frontends;
using HartsyInference.Audio.Models.Bark;
using HartsyInference.Audio.Models.Codecs.EnCodec;
using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Csm;
using HartsyInference.Audio.Models.Dia;
using HartsyInference.Audio.Models.Kokoro;
using HartsyInference.Audio.Models.Orpheus;
using HartsyInference.Audio.Phonemizer.Espeak;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>The text-to-speech model registry: catalog id → descriptor, plus the shared runner cache. Adding a model is a descriptor, not a class.</summary>
internal static class TtsCatalog
{
    /// <summary>Longest sentence Kokoro is handed whole, in characters of text. PLBERT has 512 positions and that is
    /// a count of phonemes after G2P, which expands digits and adds stress marks, so the text bound stays well under it.</summary>
    private const int KokoroMaxSentenceChars = 300;

    /// <summary>Resolves a catalog id to its descriptor, or throws naming what is available.</summary>
    internal static TtsModelDescriptor Resolve(string id)
    {
        if (Registry.TryGetValue(id ?? string.Empty, out TtsModelDescriptor? descriptor))
        {
            return descriptor;
        }
        throw new NotSupportedException(
            $"No speech model '{id}' is registered. Available: {string.Join(", ", Registry.Keys)} "
            + "(pass a variant as 'id:variant', e.g. 'kokoro:af_heart').");
    }

    private static Dictionary<string, TtsModelDescriptor>? _registry;

    // Built on first use, not in a static initializer: the descriptor properties below would still be null if the
    // map were materialized while this type's static initializers were still running.
    private static Dictionary<string, TtsModelDescriptor> Registry => _registry ??= new(StringComparer.OrdinalIgnoreCase)
    {
        ["vibevoice"] = VibeVoice,
        ["kokoro"] = Kokoro,
        ["bark"] = BarkTtsModel.Descriptor,
        ["dia"] = DiaTtsModel.Descriptor,
        ["orpheus"] = OrpheusTtsModel.Descriptor,
        ["hurston-1"] = HurstonTtsModel.Descriptor,
        ["csm"] = CsmTtsModel.Descriptor,
        ["neutts"] = NeuTtsModel.Descriptor,
        ["fishspeech"] = FishSpeechModel.Descriptor,
        ["fishaudio"] = FishAudioS2Model.Descriptor,
        ["fishaudio-drama3"] = FishAudioDrama3Model.Descriptor,
        ["drama3"] = FishAudioDrama3Model.Descriptor,
        ["breeze"] = BreezeTtsModel.Descriptor,
        ["cosyvoice"] = CosyVoiceModel.Descriptor,
        ["f5"] = F5TtsModel.Descriptor,
        ["qwen3tts"] = Qwen3TtsModel.Descriptor,
        ["chatterbox"] = ChatterboxModel.Descriptor,
        ["kyutaitts"] = KyutaiTtsModel.Descriptor,
        ["piper"] = PiperModel.Descriptor,
        ["melotts"] = MeloTtsModel.Descriptor,
        ["sparktts"] = SparkTtsModel.Descriptor,
        ["pockettts"] = PocketTtsModel.Descriptor,
        ["styletts2"] = StyleTts2Model.Descriptor,
        ["zonos"] = ZonosModel.Descriptor,
        ["gptsovits"] = GptSoVitsModel.Descriptor,
        ["zipvoice"] = ZipVoiceModel.Descriptor,
        ["auk"] = AukModel.Descriptor,
        ["indextts"] = IndexTtsModel.Descriptor,
        ["indextts2"] = IndexTts2Model.Descriptor,
    };

    /// <summary>VibeVoice — long-form multi-speaker synthesis (default, 1.5B) or the single-speaker low-latency Realtime-0.5B variant (<c>vibevoice:realtime</c>). Both need a 24 kHz voice reference.</summary>
    internal static TtsModelDescriptor VibeVoice { get; } = new TtsModelDescriptor
    {
        ResolveRepo = variant => IsRealtimeVariant(variant) ? "microsoft/VibeVoice-Realtime-0.5B" : "microsoft/VibeVoice-1.5B",
        LoadAsync = async (_, variant, cancel) =>
        {
            if (IsRealtimeVariant(variant))
            {
                VibeVoiceStreamingPipeline pipeline = await VibeVoiceStreamingPipeline.LoadAsync(cancel).ConfigureAwait(false);
                float[] SynthRt(IBackend backend, TtsJob job)
                {
                    if (job.ReferenceWavPath is null)
                        throw new InvalidOperationException(
                            "VibeVoice-Realtime needs a voice reference — supply a short WAV clip as the request's reference.");
                    return pipeline.Synthesize(backend, job.Text, job.ReferenceWavPath, cfgScale: job.CfgScale is > 0 ? (float)job.CfgScale.Value : 1.5f,
                        diffusionSteps: job.NfeStep, seed: job.Seed);
                }
                IAsyncEnumerable<AudioChunk> StreamRt(IBackend backend, TtsJob job, CancellationToken cancel)
                {
                    if (job.ReferenceWavPath is null)
                        throw new InvalidOperationException(
                            "VibeVoice-Realtime needs a voice reference — supply a short WAV clip as the request's reference.");
                    return pipeline.SynthesizeStream(backend, job.Text, job.ReferenceWavPath, maxNewFrames: 600,
                        cfgScale: job.CfgScale is > 0 ? (float)job.CfgScale.Value : 1.5f, diffusionSteps: job.NfeStep,
                        seed: job.Seed, cancel);
                }
                return new StreamingTtsRunner(VibeVoiceStreamingPipeline.SampleRate, SynthRt, StreamRt, pipeline);
            }

            // The config is a small companion the loader does not parse; the weights resolve like every other repo's:
            // the merged single file when it is on disk, else the shard index and its shards.
            await AudioModelCache.GetAsync("microsoft/VibeVoice-1.5B", "config.json", "tts", ct: cancel).ConfigureAwait(false);
            (IReadOnlyDictionary<string, Tensor> weights15, IDisposable[] weightLoaders15) = await AudioCheckpoints
                .LoadAsync("microsoft/VibeVoice-1.5B", "tts", cancel).ConfigureAwait(false);
            // The pipeline's LM keeps borrowed views into these mappings, so they are not disposed here.
            VibeVoicePipeline pipeline15 = VibeVoicePipeline.FromWeights(weights15);
            float[] Synth(IBackend backend, TtsJob job)
            {
                if (job.ReferenceWavPath is null)
                {
                    throw new InvalidOperationException(
                        "VibeVoice needs a voice reference — supply a short WAV clip as the request's reference.");
                }
                return pipeline15.Synthesize(backend, [job.Text], [job.ReferenceWavPath], maxNewTokens: 1024,
                    progress: null, temperature: 0.95f, topP: 0.95f, seed: job.Seed,
                    cfgScale: job.CfgScale, diffusionSteps: job.NfeStep);
            }
            IAsyncEnumerable<AudioChunk> Stream(IBackend backend, TtsJob job, CancellationToken cancel)
            {
                if (job.ReferenceWavPath is null)
                {
                    throw new InvalidOperationException(
                        "VibeVoice needs a voice reference — supply a short WAV clip as the request's reference.");
                }
                return pipeline15.SynthesizeStream(backend, [job.Text], [job.ReferenceWavPath], maxNewTokens: 1024,
                    progress: null, temperature: 0.95f, topP: 0.95f, seed: job.Seed,
                    cfgScale: job.CfgScale, diffusionSteps: job.NfeStep, cancel);
            }
            return new StreamingTtsRunner(VibeVoicePipeline.SampleRate, Synth, Stream, pipeline15);
        },
    };

    /// <summary>Matches the <c>vibevoice:realtime</c> / <c>vibevoice:realtime-0.5b</c> variant token.</summary>
    private static bool IsRealtimeVariant(string variant) =>
        (variant ?? string.Empty).Contains("realtime", StringComparison.OrdinalIgnoreCase);

    /// <summary>Kokoro-82M — fast CPU-capable TTS at 24 kHz; the voice's first letter picks its language's front-end
    /// (<see cref="KokoroFrontend"/>), and voice packs are fetched per voice (default <c>af_heart</c>).</summary>
    internal static TtsModelDescriptor Kokoro { get; } = new TtsModelDescriptor
    {
        ResolveRepo = _ => "hexgrad/Kokoro-82M",
        LoadAsync = async (_, _, cancel) =>
        {
            KokoroFrontend frontends = new();
            await frontends.ForVoiceAsync("af_heart", cancel).ConfigureAwait(false);
            KokoroPipeline pipeline = await KokoroPipeline.LoadAsync(cancel).ConfigureAwait(false);
            await EnsureKokoroVoiceAsync("af_heart", cancel).ConfigureAwait(false);
            float[] Synth(IBackend backend, TtsJob job)
            {
                string voice = KokoroVoice(job);
                Func<string, string> g2p = frontends.ForVoiceAsync(voice, job.Cancel).GetAwaiter().GetResult();
                EnsureKokoroVoiceAsync(voice, job.Cancel).GetAwaiter().GetResult();
                return pipeline.Synthesize(backend, KokoroPhonemes(g2p, job.Text), voiceName: voice,
                    speed: KokoroSpeed(job), cancel: job.Cancel);
            }
            // Through SpeechService.SynthesizeStreamAsync the runtime holds _genLock for this whole stream; the
            // old text-split loop released it between chunks.
            async IAsyncEnumerable<AudioChunk> Stream(IBackend backend, TtsJob job, [EnumeratorCancellation] CancellationToken cancel)
            {
                string voice = KokoroVoice(job);
                float speed = KokoroSpeed(job);
                Func<string, string> g2p = await frontends.ForVoiceAsync(voice, cancel).ConfigureAwait(false);
                await EnsureKokoroVoiceAsync(voice, cancel).ConfigureAwait(false);
                await foreach (AudioChunk chunk in SentenceChunkedSynthesis.StreamBySentence(job.Text, 24_000,
                    (sentence, token) => pipeline.Synthesize(backend, g2p(sentence), voiceName: voice, speed: speed,
                        cancel: token),
                    static (work, token) => Task.Run(work, token),
                    SentenceSplitter.MinSentenceLength, KokoroMaxSentenceChars, cancel).ConfigureAwait(false))
                {
                    yield return chunk;
                }
            }
            return new StreamingTtsRunner(24_000, Synth, Stream, pipeline);
        },
    };

    /// <summary>Phonemizes each line on its own and joins them with newlines, which
    /// <see cref="KokoroPhonemeChunker"/> keeps as chunk boundaries: the reference <c>KPipeline</c> splits its input on
    /// newlines before phonemizing.</summary>
    private static string KokoroPhonemes(Func<string, string> g2p, string text)
    {
        string[] lines = text.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.Length <= 1 ? g2p(text) : string.Join('\n', lines.Select(g2p));
    }

    private static string KokoroVoice(TtsJob job) => string.IsNullOrEmpty(job.Voice) ? "af_heart" : job.Voice;

    private static float KokoroSpeed(TtsJob job) => job.Speed.HasValue ? (float)job.Speed.Value : 1f;

    /// <summary>Ensures a Kokoro voice pack exists as the raw-float32 <c>.bin</c> the engine reads. The HF repo ships each voice as a torch-saved <c>.pt</c> whose single contiguous f32 storage at <c>*/data/0</c> is that payload.</summary>
    private static async Task EnsureKokoroVoiceAsync(string voiceSpec, CancellationToken cancel)
    {
        // A blend ("af_bella,af_sky") needs each of its packs; the pipeline mixes them.
        foreach ((string voice, float _) in KokoroVoiceMix.Parse(voiceSpec).Parts)
            await EnsureKokoroVoicePackAsync(voice, cancel).ConfigureAwait(false);
    }

    private static async Task EnsureKokoroVoicePackAsync(string voiceName, CancellationToken cancel)
    {
        string repoDir = AudioModelCache.GetRepoDirectory("hexgrad/Kokoro-82M", "tts");
        string binPath = Path.Combine(repoDir, "voices", $"{voiceName}.bin");
        if (File.Exists(binPath))
        {
            return;
        }
        Logs.Info($"[Audio][Kokoro] Fetching voice pack '{voiceName}'...");
        string ptPath = await AudioModelCache.GetAsync("hexgrad/Kokoro-82M", $"voices/{voiceName}.pt", category: "tts", ct: cancel).ConfigureAwait(false);
        Directory.CreateDirectory(Path.GetDirectoryName(binPath)!);
        string tempPath = binPath + ".tmp";
        // A converted voice is one contiguous F32 tensor; its payload is the .bin byte for byte.
        if (AnyFormatCheckpointLoader.IsSafeTensors(ptPath))
        {
            using (FileStream source = File.OpenRead(ptPath))
            using (FileStream destination = File.Create(tempPath))
            {
                byte[] length = new byte[8];
                source.ReadExactly(length);
                source.Seek(8 + BitConverter.ToInt64(length), SeekOrigin.Begin);
                await source.CopyToAsync(destination, cancel).ConfigureAwait(false);
            }
            File.Move(tempPath, binPath, overwrite: true);
            Logs.Info($"[Audio][Kokoro] Voice pack '{voiceName}' ready.");
            return;
        }
        using ZipArchive zip = ZipFile.OpenRead(ptPath);
        ZipArchiveEntry storage = zip.Entries.FirstOrDefault(e => e.FullName.Replace('\\', '/').EndsWith("/data/0", StringComparison.Ordinal))
            ?? throw new InvalidOperationException($"Unexpected Kokoro voice format in '{ptPath}' — no tensor storage entry.");
        using (Stream source = storage.Open())
        using (FileStream destination = File.Create(tempPath))
        {
            await source.CopyToAsync(destination, cancel).ConfigureAwait(false);
        }
        File.Move(tempPath, binPath, overwrite: true);
        Logs.Info($"[Audio][Kokoro] Voice pack '{voiceName}' ready.");
    }
}
