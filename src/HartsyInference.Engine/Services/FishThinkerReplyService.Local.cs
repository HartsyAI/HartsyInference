using System.Security.Cryptography;
using System.Text;
using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class FishThinkerReplyService
{
    private const int Closed = 2;
    private ShardedSafeTensorSet? _shards;
    private Dictionary<string, Tensor>? _weights;

    /// <summary>Open a trusted local Realtime1-Mini Thinker BF16 directory for sequential spoken turns.</summary>
    /// <remarks>Targets fishaudio/realtime1-mini-thinker revision ef956067ef3ec89fc59d9391719b5472854d8a59.
    /// Checks the metadata and shard layout, not the contents of the weight payloads. Keep the files unchanged
    /// and the dedicated backend alive until disposal. Expert slices borrow the shard mappings. No downloads.</remarks>
    public static FishThinkerReplyService OpenLocal(IBackend backend, string directory, int maxSequenceLength,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSequenceLength);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, 262144);
        cancellationToken.ThrowIfCancellationRequested();
        string root = Path.GetFullPath(directory);
        string config = Encoding.UTF8.GetString(Read("config.json", 5041,
            "9CD7A0F4CC1F3EAF9533189B44C395CD1BC8999E7009BD2F66A431CCF8080026"));
        string template = Encoding.UTF8.GetString(Read("chat_template.jinja", 7756,
            "A4AEE8AFCF2E0711942CF848899BE66016F8D14A889FF9EDE07BCA099C28F715"));
        Read("model.safetensors.index.json", 184088, "E61339D22C4FC67D2B6D5F38620A9D0A9690D2A216A12661E5DEAB019EFA0CD4");
        using MemoryStream vocabulary = new(Read("tokenizer.json", 20787031,
            "56859AB30E3663E812839D283275075D27470571CF2F8692D6A5687F4DD43C58"), writable: false);
        ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(vocabulary, extraStopIds: [248046], eosToken: "<|im_end|>");
        cancellationToken.ThrowIfCancellationRequested();
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        ShardedSafeTensorSet shards = ShardedSafeTensorSet.OpenIndex(root,
            new ShardSetOptions { AdviseRandom = true, ExpectedTotalBytes = 72338863104 });
        FishThinkerSession? session = null;
        try
        {
            // Digest the ordered header hashes before creating views. This binds names, dtypes, shapes
            // and offsets without bringing 72 GB of tensor data into memory for a startup check.
            using IncrementalHash layout = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            foreach (SafeTensorShard shard in shards.Shards)
            {
                cancellationToken.ThrowIfCancellationRequested();
                layout.AppendData(Convert.FromHexString(CheckpointIdentity.Of(shard.Path).HeaderSha256));
            }
            if (Convert.ToHexString(layout.GetHashAndReset()) != "DF35AA0A7E49D77F5DA085B338A8857AE3C01BA8D92E620C75F7614C478165CE")
            {
                throw new InvalidDataException("Unexpected Realtime1-Mini Thinker shard layout.");
            }
            foreach (string key in shards.Inventory.Keys)
            {
                cancellationToken.ThrowIfCancellationRequested();
                // Skip the optional multi-token predictor.
                if (key == "lm_head.weight" || key.StartsWith("model.language_model.", StringComparison.Ordinal)
                    || key.StartsWith("audio_encoder.", StringComparison.Ordinal))
                {
                    weights.Add(key, shards.GetTensor(key));
                }
            }
            session = FishThinkerSession.FromHuggingFace(backend, config, weights, maxSequenceLength);
            cancellationToken.ThrowIfCancellationRequested();
            return new FishThinkerReplyService(session, tokenizer, template) { _shards = shards, _weights = weights };
        }
        catch
        {
            Release(session, weights, shards);
            throw;
        }

        byte[] Read(string name, int length, string digest)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using FileStream input = File.OpenRead(Path.Combine(root, name));
            if (input.Length != length) throw new InvalidDataException($"Unexpected Thinker file length for {name}.");
            byte[] bytes = new byte[length];
            input.ReadExactly(bytes);
            if (Convert.ToHexString(SHA256.HashData(bytes)) != digest)
            {
                throw new InvalidDataException($"Unexpected Thinker content for {name}.");
            }
            return bytes;
        }
    }

    /// <summary>Close between turns. Only a service created by <see cref="OpenLocal"/> owns the session and checkpoint.</summary>
    public void Dispose()
    {
        int previous = Interlocked.CompareExchange(ref _active, Closed, 0);
        if (previous == Closed) return;
        if (previous != 0) throw new InvalidOperationException("Finish the active Thinker turn before closing the service.");
        if (_shards is not null) Release(_session, _weights!, _shards);
    }

    private static void Release(FishThinkerSession? session, Dictionary<string, Tensor> weights, ShardedSafeTensorSet shards)
    {
        try
        {
            session?.Dispose();
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
            shards.Dispose();
        }
    }
}
