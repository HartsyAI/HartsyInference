using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Pipelines;

/// <summary>Cohere Transcribe 2 as a speech-to-text pipeline: 14 languages, one pass per window of up to 35 s and longer audio split at its quiet
/// points. Two checkpoints share the architecture: the 2B model (<see cref="FullRepo"/>) and the nano (<see cref="NanoRepo"/>); both are Apache-2.0.
/// The repos are pinned by commit and every file by SHA-256, so a changed upstream cannot change what loads.</summary>
public sealed class CohereAsrPipeline : IAudioPipeline
{
    /// <summary>The 2B checkpoint.</summary>
    public const string FullRepo = "CohereLabs/cohere-transcribe-2.0";

    /// <summary>The nano checkpoint.</summary>
    public const string NanoRepo = "CohereLabs/cohere-transcribe-2.0-nano";

    private const string Category = "stt";
    private const string FullRevision = "e7a14c47621a0b2f905fe22e42f601ac0e218201";
    private const string NanoRevision = "d99838e261282b5198596c33d7a106ca66230ff0";

    private readonly CohereAsrModel _model;
    private int _disposed;

    private CohereAsrPipeline(string modelName, CohereAsrModel model)
    {
        ModelName = modelName;
        _model = model;
    }

    /// <inheritdoc/>
    public string ModelName { get; }

    /// <summary>Whether <paramref name="repo"/> is one of the pinned checkpoints.</summary>
    public static bool IsPinned(string repo) => PinFor(repo) is not null;

    /// <summary>The files a checkpoint pulls, each pinned by digest, the weights last (their presence marks the model installed).</summary>
    public static IReadOnlyList<AudioModelFile> ModelFiles(string repo)
    {
        (string _, string configDigest, string weightsDigest) = PinFor(repo)
            ?? throw new NotSupportedException($"'{repo}' is not a pinned Cohere Transcribe checkpoint; pass a local folder to {nameof(FromFolder)}.");
        return
        [
            new("tokenizer.json", Sha256: "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
            new("processor_config.json", Sha256: "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"),
            new("alignment_tokenizer/tokenizer.json", Sha256: "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"),
            new("config.json", Sha256: configDigest),
            new("model.safetensors", Sha256: weightsDigest),
        ];
    }

    /// <summary>The git revision a checkpoint is pinned to.</summary>
    public static string Revision(string repo) => (PinFor(repo) ?? throw new NotSupportedException($"'{repo}' is not a pinned Cohere Transcribe checkpoint.")).Revision;

    /// <summary>Loads a pinned checkpoint, downloading <see cref="ModelFiles"/> on first use.</summary>
    public static async Task<CohereAsrPipeline> LoadAsync(string repo, CancellationToken ct = default)
    {
        IReadOnlyDictionary<string, string> files = await AudioModelCache
            .FetchAllAsync(repo, ModelFiles(repo), Category, revision: Revision(repo), ct: ct).ConfigureAwait(false);
        string folder = Path.GetDirectoryName(files["model.safetensors"])!;
        return await Task.Run(() => new CohereAsrPipeline(repo, CohereAsrModel.Load(folder)), ct).ConfigureAwait(false);
    }

    /// <summary>Loads a checkpoint from a local folder (config, weights, tokenizer), as a placed or converted copy would sit.</summary>
    public static CohereAsrPipeline FromFolder(string folder) => new(folder, CohereAsrModel.Load(folder));

    /// <summary>Transcribes mono 16 kHz audio of any length.</summary>
    /// <param name="language">A code of <see cref="CohereAsrTokenizer.Languages"/>, or null to let the model detect it.</param>
    /// <param name="verbatim">The verbatim style (numbers and fillers as spoken) rather than the clean one.</param>
    public string Transcribe(IBackend backend, float[] audio, string? language = null, bool verbatim = true, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _model.Transcribe(backend, audio, language, verbatim, cancel);
    }

    /// <summary>Transcribes mono 16 kHz audio of any length and times every word (see <see cref="CohereAsrModel.TranscribeWithWords"/>).</summary>
    /// <param name="text">Words to time instead of a transcript; the clip must fit one window.</param>
    public CohereAsrTranscript TranscribeWithWords(IBackend backend, float[] audio, string? language = null, bool verbatim = true, string? text = null,
        CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _model.TranscribeWithWords(backend, audio, language, verbatim, text, cancel: cancel);
    }

    /// <summary>Every tensor the backend should preload.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => [.. _model.Encoder.EnumerateWeights(), .. _model.Decoder.EnumerateWeights()];

    /// <summary>The loaded model.</summary>
    public CohereAsrModel Model => _model;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _model.Dispose();
        }
    }

    private static (string Revision, string ConfigDigest, string WeightsDigest)? PinFor(string repo) => repo switch
    {
        FullRepo => (FullRevision, "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
            "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"),
        NanoRepo => (NanoRevision, "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95",
            "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
        _ => null,
    };
}
