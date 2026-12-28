using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Identity of a streamed HF release. Its inventory pin covers every tensor, including the ones the text model skips.</summary>
internal sealed record PinnedTextRelease(string Name, string Config, string Tokenizer, string Template, string Index,
    string Inventory, long PayloadBytes, long ShardedBytes, int ShardCount, string? TokenizerConfig = null, bool AdviseRandom = false)
{
    /// <summary>Opens just the headers. A packed release may carry its exact UTF-8 chat template as metadata.</summary>
    internal VerifiedTextCheckpoint Open(string directory, CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        Require("config.json", Config);
        Require("tokenizer.json", Tokenizer);
        if (TokenizerConfig is not null) Require("tokenizer_config.json", TokenizerConfig);
        bool indexed = File.Exists(Path.Combine(directory, HfCheckpointDirectory.IndexFileName));
        if (indexed) Require(HfCheckpointDirectory.IndexFileName, Index);
        if (Directory.EnumerateFiles(directory, "*.safetensors.index.json").Count() != (indexed ? 1 : 0))
            throw new HartsyInferenceException($"Unexpected safetensors index for {Name} in '{directory}'.");
        string[] files = Directory.GetFiles(directory, "*.safetensors");
        int expected = indexed ? ShardCount : 1;
        if (files.Length != expected)
            throw new HartsyInferenceException($"Expected {expected} .safetensors file(s) for {Name} in '{directory}', found {files.Length}. "
                + "Keep the original shards and the consolidated file in separate directories.");

        cancel.ThrowIfCancellationRequested();
        ShardSetOptions options = new() { ExpectedTotalBytes = PayloadBytes, AdviseRandom = AdviseRandom };
        ShardedSafeTensorSet weights = indexed
            ? ShardedSafeTensorSet.OpenIndex(directory, options)
            : ShardedSafeTensorSet.OpenFiles(files, options);
        try
        {
            cancel.ThrowIfCancellationRequested();
            if (indexed && (weights.Shards.Count != ShardCount || weights.Shards.Sum(s => s.Header.FileLength) != ShardedBytes))
                throw new HartsyInferenceException($"Expected {ShardCount} original {Name} shards totalling {ShardedBytes} bytes.");
            // The reader already excludes overlapping extents and checks dtype, shape and bounds.
            if (weights.Shards.Sum(s => s.Header.FileLength - s.Header.DataStart) != PayloadBytes
                || InventoryHash(weights.Inventory, cancel) != Inventory)
                throw new HartsyInferenceException($"The {Name} tensor inventory does not match the complete release.");
            string path = Path.Combine(directory, "chat_template.jinja");
            byte[]? source = null;
            if (File.Exists(path))
            {
                Require("chat_template.jinja", Template);
                source = File.ReadAllBytes(path);
            }
            else if (!indexed && weights.Shards[0].Header.Metadata?.TryGetValue("chat_template", out string? embedded) == true)
                source = Encoding.UTF8.GetBytes(embedded);
            if (source is null || !Convert.ToHexString(SHA256.HashData(source)).Equals(Template, StringComparison.OrdinalIgnoreCase))
                throw new HartsyInferenceException($"Expected the original {Name} chat_template.jinja or its packed chat_template metadata.");
            return new VerifiedTextCheckpoint(weights, Encoding.UTF8.GetString(source));
        }
        catch
        {
            weights.Dispose();
            throw;
        }

        void Require(string file, string hash)
        {
            if (ArtifactProvenance.HashFile(Path.Combine(directory, file)) != hash)
                throw new HartsyInferenceException($"Expected the original {Name} '{file}' (SHA-256 {hash}).");
        }
    }

    /// <summary>Ordinal name order. Per row, NUL-terminated UTF-8 name and dtype, little-endian i32 rank and i64 dimensions.
    /// File order, metadata, offsets and padding before the payload do not change the digest.</summary>
    internal static string InventoryHash(IReadOnlyDictionary<string, TensorLocation> inventory, CancellationToken cancel)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> shape = stackalloc byte[sizeof(int) + TensorShape.MaxRank * sizeof(long)];
        foreach ((string name, TensorLocation tensor) in inventory.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            cancel.ThrowIfCancellationRequested();
            if (name.Contains('\0')) throw new HartsyInferenceException("A pinned tensor name cannot contain NUL.");
            hash.AppendData(Encoding.UTF8.GetBytes(name));
            hash.AppendData("\0"u8);
            hash.AppendData(Encoding.UTF8.GetBytes(tensor.DType.Name));
            hash.AppendData("\0"u8);
            BinaryPrimitives.WriteInt32LittleEndian(shape, tensor.Shape.Rank);
            int length = sizeof(int);
            for (int dim = 0; dim < tensor.Shape.Rank; dim++)
            {
                BinaryPrimitives.WriteInt64LittleEndian(shape[length..], tensor.Shape[dim]);
                length += sizeof(long);
            }
            hash.AppendData(shape[..length]);
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }
}

/// <summary>Transfers exactly the inspected set to the model. A preview or failed prompt releases it without mapping any tensor.</summary>
internal sealed class VerifiedTextCheckpoint(ShardedSafeTensorSet weights, string template) : IDisposable
{
    private ShardedSafeTensorSet? _weights = weights;

    internal string Template { get; } = template;

    internal ShardedSafeTensorSet TakeWeights() =>
        Interlocked.Exchange(ref _weights, null) ?? throw new ObjectDisposedException(nameof(VerifiedTextCheckpoint));

    public void Dispose() => Interlocked.Exchange(ref _weights, null)?.Dispose();
}
