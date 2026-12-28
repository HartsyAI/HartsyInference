using System.Diagnostics.CodeAnalysis;
using System.Security.Cryptography;
using HartsyInference.Core.Memory.Host;

namespace HartsyInference.ModelAssets.Gguf;

/// <summary>Short-lived header copies for repeated placement probes. The weak entries are disposable under GC pressure.
/// A path is only a lookup hint. Changed headers invalidate even if a symlink, file length and timestamp stayed the same.</summary>
internal sealed record GgufHeaderCache(int Length, byte[] Digest, GgufMetadata Metadata, GgufTensorDescriptor[] Tensors)
{
    private static readonly Dictionary<string, WeakReference<GgufHeaderCache>> Entries = new(StringComparer.Ordinal);

    internal static unsafe bool TryRead(string path, MmapHandle part, [NotNullWhen(true)] out GgufHeaderCache? entry)
    {
        entry = null;
        lock (Entries)
        {
            if (!Entries.TryGetValue(path, out WeakReference<GgufHeaderCache>? weak) || !weak.TryGetTarget(out entry)) return false;
        }
        if (entry.Length > part.ByteLength) return false;
        ReadOnlySpan<byte> prefix = new(part.BasePointer, entry.Length);
        return SHA256.HashData(prefix).AsSpan().SequenceEqual(entry.Digest);
    }

    internal static unsafe void Remember(string path, MmapHandle part, long length, GgufMetadata metadata, List<GgufTensorDescriptor> tensors)
    {
        if (length is <= 0 or > (16L << 20) || length > part.ByteLength || tensors.Count > 65536) return;
        ReadOnlySpan<byte> prefix = new(part.BasePointer, (int)length);
        GgufHeaderCache entry = new((int)length, SHA256.HashData(prefix), metadata.Copy(), [.. tensors.Select(static tensor => tensor.Copy())]);
        lock (Entries)
        {
            if (Entries.Count >= 32) Entries.Clear();
            Entries[path] = new WeakReference<GgufHeaderCache>(entry);
        }
    }
}
