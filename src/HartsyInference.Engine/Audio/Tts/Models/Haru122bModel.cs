using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Audio;

/// <summary>Haru-122B A10B Preview (<c>OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF</c>): Haru's full-duplex speech-to-speech model on a
/// 48-layer Qwen3.5 mixture-of-experts trunk (a Japanese-pruned bank of 160 experts, or 192, with a trained router bias), its experts stored as
/// NVFP4. Apache-2.0 for the weights and the code; the codec is the MIT VibeVoice acoustic tokenizer, whose card forbids voice impersonation
/// without recorded consent and real-time voice conversion.
///
/// <para>The experts stay packed and mapped from the GGUF. A device expert cache holds the ones routed most and uploads the rest as they are
/// routed, so the model needs a CUDA device with room for its dense weights and not for all its experts.</para></summary>
internal static class Haru122bModel
{
    internal const string Repo = "OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF";

    /// <summary>The release every hash below was taken from.</summary>
    internal const string Revision = "36b30b108f1a864a13826b95a72dbe7d61132763";

    /// <summary>The catalog ids this model registers under; a bare id is the 160-expert release.</summary>
    internal static readonly string[] CatalogIds = ["haru-122b"];

    private const string Category = "tts";
    private const string ConfigFile = "config.json";
    private const string TokenizerFile = "tokenizer.json";
    private const string CodecFile = "codec.safetensors";
    private const int Layers = 48, Hidden = 3072, ExpertWidth = 1024;
    private const long NvfpBlockElements = 64, NvfpBlockBytes = 36;

    /// <summary>The audio file (head and projectors) and the codec, which both live on the device.</summary>
    private const long SpeechFileBytes = 1_083_769_096L + 1_374_843_134L;

    /// <summary>Device bytes kept free of the expert cache for the attention caches, the recurrent state, the head and the codec's activations.</summary>
    internal const long ReserveBytes = 2560L << 20;

    /// <summary>One pruned release: its expert count and the files that differ between releases.</summary>
    internal sealed record Release(string Name, int Experts, AudioModelFile FirstShard, AudioModelFile SecondShard, AudioModelFile Audio, long GgufBytes);

    private static readonly Release Experts160 = new("160e", 160,
        new("160e/Haru-122B-A10B-Preview-NVFP4-JA-160e-00001-of-00002.gguf", Sha256: "ece22ef9bbd0bdb9eb664efc2d6c74c1b9bdb5daa295d54c4a76fbe133a752a0"),
        new("160e/Haru-122B-A10B-Preview-NVFP4-JA-160e-00002-of-00002.gguf", Sha256: "0b3e955e8a32f82055085e7040cf7d6610b6305c58a6f17144482229319e94c0"),
        new("160e/Haru-122B-A10B-Preview-NVFP4-audio.safetensors", Sha256: "e1b7ab92cae51169d61e71d05f919a817dacd0eba6db3108a35b9951d2d76c78"),
        34_834_325_344L + 18_263_690_304L);

    private static readonly Release Experts192 = new("192e", 192,
        new("192e/Haru-122B-A10B-Preview-NVFP4-JA-192e-00001-of-00002.gguf", Sha256: "1a7b82bf03527dc956cce6dc68d4730d2abe0afc791779fa5c39539051396436"),
        new("192e/Haru-122B-A10B-Preview-NVFP4-JA-192e-00002-of-00002.gguf", Sha256: "f114af0b91ee18a1c2aec62b4937b332aef6e50151dcfec195e7c76a40b3bb66"),
        new("192e/Haru-122B-A10B-Preview-NVFP4-audio.safetensors", Sha256: "e1b7ab92cae51169d61e71d05f919a817dacd0eba6db3108a35b9951d2d76c78"),
        35_004_191_552L + 26_266_468_448L);

    internal static TtsModelDescriptor Descriptor { get; } = new TtsModelDescriptor
    {
        ResolveRepo = _ => Repo,
        ResolveCacheTag = variant => Parse(variant) == Experts160 ? "" : Parse(variant).Name,
        ResolveFiles = (variant, _) => Task.FromResult(Files(variant)),
        IsDuplex = true,
        LoadAsync = LoadAsync,
    };

    /// <summary>The release a variant names: empty or the catalog id for the 160-expert one, <c>160e</c> or <c>192e</c>.</summary>
    internal static Release Parse(string variant)
    {
        if (string.IsNullOrEmpty(variant) || CatalogIds.Contains(variant, StringComparer.OrdinalIgnoreCase)
            || string.Equals(variant, Experts160.Name, StringComparison.OrdinalIgnoreCase))
        {
            return Experts160;
        }
        return string.Equals(variant, Experts192.Name, StringComparison.OrdinalIgnoreCase)
            ? Experts192
            : throw new ArgumentException($"Unknown Haru-122B release '{variant}'; expected 160e or 192e (for example 'haru-122b:192e').", nameof(variant));
    }

    /// <summary>The files of the pinned release: the shared config, tokenizer and codec, the audio file, the second shard, and the first shard
    /// last, which is the file the GGUF reader opens and which finds the second beside it.</summary>
    internal static IReadOnlyList<AudioModelFile> Files(string variant)
    {
        Release release = Parse(variant);
        return
        [
            new(ConfigFile, Sha256: "0af8c11820138528b1b596f8dbf90f5b4e696f1343270e8869e6718c5ee1cbe0"),
            new(TokenizerFile, Sha256: "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
            new(CodecFile, Sha256: "18ba7d8e48034f7ffc5ecd91c95f1d1756d17bca4c0593644143ad556a3222f3"),
            release.Audio,
            release.SecondShard,
            release.FirstShard,
        ];
    }

    /// <summary>Bytes of the routed experts of <paramref name="release"/>: three NVFP4 projections of 1024 x 3072 per expert, in every layer.</summary>
    internal static long ExpertBytes(Release release) =>
        3L * Layers * release.Experts * ((long)ExpertWidth * Hidden / NvfpBlockElements) * NvfpBlockBytes;

    /// <summary>What a device must hold, in words, for the refusal of a backend that cannot serve the packed experts.</summary>
    internal static string Requirement(Release release, string backendName)
    {
        long experts = ExpertBytes(release);
        long dense = release.GgufBytes - experts;
        long expanded = 3L * Layers * release.Experts * ExpertWidth * Hidden * sizeof(float);
        return $"Haru-122B ({release.Name}) keeps its {release.Experts} NVFP4 experts packed and serves them from a CUDA expert cache; {backendName} has no packed "
            + $"NVFP4 multiply, and widening the experts to F32 would take {Gib(expanded)}. It needs a CUDA device with room for about {Gib(dense)} of dense weights "
            + $"plus the codec and head and {Gib(ReserveBytes)} of working memory, then as much expert cache as is left ({Gib(experts)} would hold every expert), "
            + $"and about {Gib(release.GgufBytes)} of host memory to map the GGUF.";
    }

    /// <summary>Device bytes the model needs before any expert cache: the dense trunk (the GGUF without its experts), the head and projectors, the
    /// codec, the working memory and room for one expert.</summary>
    internal static long MinimumDeviceBytes(Release release)
    {
        long dense = release.GgufBytes - ExpertBytes(release);
        return dense + SpeechFileBytes + ReserveBytes + ExpertBytes(release) / ((long)Layers * release.Experts);
    }

    /// <summary>Refuses a device whose total memory cannot hold <see cref="MinimumDeviceBytes"/>, before anything is downloaded.</summary>
    internal static void CheckDeviceMemory(Release release, long totalBytes, string backendName)
    {
        long needed = MinimumDeviceBytes(release);
        if (totalBytes < needed)
        {
            throw new NotSupportedException($"{Requirement(release, backendName)} This device has {Gib(totalBytes)} in total; the minimum is {Gib(needed)}.");
        }
    }

    private static string Gib(long bytes) => $"{bytes / (double)(1L << 30):0.#} GiB";

    private static async Task<ITtsRunner> LoadAsync(TtsLoadContext context, string variant, CancellationToken cancel)
    {
        Release release = Parse(variant);
        IBackend backend = context.Backend;
        if (!backend.Device.IsCuda)
        {
            throw new NotSupportedException(Requirement(release, backend.Capabilities.Name));
        }
        CheckDeviceMemory(release, backend.GetVramInfo().TotalBytes, backend.Capabilities.Name);
        IReadOnlyDictionary<string, string> paths = await AudioModelCache.FetchAllAsync(Repo, Files(variant), Category, Revision, ct: cancel).ConfigureAwait(false);
        HaruPipeline pipeline = await Task.Run(() => HaruPipeline.LoadGguf(backend, paths[ConfigFile], paths[TokenizerFile], paths[release.FirstShard.Name],
            [paths[release.Audio.Name], paths[CodecFile]], attachExpertOffload: target => AttachExperts(backend, release, target)), cancel).ConfigureAwait(false);
        Logs.Info($"[Audio][Haru] Haru-122B {release.Name} ready.");
        return new HaruModel.HaruRunner(pipeline);
    }

    /// <summary>Gives the experts a device cache of whatever the dense weights left free, less <see cref="ReserveBytes"/>.</summary>
    internal static ExpertCacheScope AttachExperts(IBackend backend, Release release, HartsyInference.LLM.Transformer.IExpertOffloadTarget target)
    {
        long free = backend.FreeMemoryBytes();
        long budget = free - ReserveBytes;
        long perExpert = ExpertBytes(release) / ((long)Layers * release.Experts);
        if (budget < perExpert)
        {
            throw new InvalidOperationException($"Haru-122B ({release.Name}) has {Gib(free)} free on {backend.Capabilities.Name} after its dense weights, and needs "
                + $"{Gib(ReserveBytes)} of working memory and room for at least one expert ({Gib(perExpert)}) beyond that.");
        }
        // The dense weights are stored in the type the GEMM takes, so a cached cast would only be an unbudgeted second copy of an expert.
        bool castsBefore = backend.CacheWeightCasts;
        backend.CacheWeightCasts = false;
        try
        {
            return new ExpertCacheScope(ExpertOffloadSetup.AttachDeviceOnly(backend, target, budget, "[Audio][Haru]"), backend, castsBefore);
        }
        catch
        {
            backend.CacheWeightCasts = castsBefore;
            throw;
        }
    }

    /// <summary>The expert cache, and the backend's cast-caching switch put back when it goes.</summary>
    internal sealed class ExpertCacheScope(HartsyInference.Core.Moe.MoeExpertOffload offload, IBackend backend, bool castsBefore) : IDisposable
    {
        /// <summary>The cache, for a caller that reads its counters.</summary>
        internal HartsyInference.Core.Moe.MoeExpertOffload Offload => offload;

        public void Dispose()
        {
            offload.Dispose();
            backend.CacheWeightCasts = castsBefore;
        }
    }
}
