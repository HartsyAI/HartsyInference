using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;

namespace HartsyInference.Engine.Recipes;

/// <summary>Recent MiniMax-H3 text-encoder outputs by <see cref="PromptEncodingKey"/>, shared by the image and video
/// recipes. The encoder is deterministic for a fixed checkpoint, presentation and vision input, so a repeat reuses its
/// states and skips the encoder (ComfyUI caches conditioning the same way).</summary>
/// <remarks><para>The cache owns host byte copies. Each <see cref="Get"/> returns a new tensor the caller owns and
/// disposes; disposing it leaves the entry intact. A hit is the stored bytes, so it is bit-identical to the encode that
/// filled the entry.</para>
/// <para>Bounded by an entry count and a host-byte cap, evicting the least recently used entry (a hit refreshes it). An
/// entry larger than the byte cap on its own is not stored, so one oversized result cannot flush everything else.</para>
/// <para>Holds managed arrays only and lives as long as the pipeline that owns it; it needs no disposal.</para></remarks>
internal sealed class PromptEncodingCache
{
    /// <summary>Entries kept per pipeline.</summary>
    internal const int DefaultMaxEntries = 8;

    /// <summary>Host bytes kept per pipeline. One H3 entry is <c>tokens x 5120 x 4</c> bytes, about 20 KB a token, so this
    /// holds a few dozen text-only prompts or a handful of reference-heavy ones.</summary>
    internal const long DefaultMaxBytes = 1L << 30;

    private readonly object _gate = new();
    private readonly int _maxEntries;
    private readonly long _maxBytes;
    private readonly LinkedList<Entry> _recency = new();
    private readonly Dictionary<PromptEncodingKey, LinkedListNode<Entry>> _byKey = new();
    private long _bytes;

    private sealed record Entry(PromptEncodingKey Key, byte[] Bytes, DType DType, TensorShape Shape,
        IReadOnlyList<(int Start, int Stop, int Tag)> TagRuns);

    internal PromptEncodingCache(int maxEntries, long maxBytes)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxEntries, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxBytes, 1L);
        _maxEntries = maxEntries;
        _maxBytes = maxBytes;
    }

    internal int Count
    {
        get
        {
            lock (_gate)
            {
                return _byKey.Count;
            }
        }
    }

    /// <summary>Host bytes held by the entries.</summary>
    internal long Bytes
    {
        get
        {
            lock (_gate)
            {
                return _bytes;
            }
        }
    }

    internal long MaxBytes => _maxBytes;

    /// <summary>Whether an entry is stored under <paramref name="key"/>. Copies nothing and leaves the recency order as it is.</summary>
    internal bool Contains(PromptEncodingKey key)
    {
        lock (_gate)
        {
            return _byKey.ContainsKey(key);
        }
    }

    /// <summary>A new copy of the states stored under <paramref name="key"/>, or null on a miss. A hit becomes the most
    /// recently used entry.</summary>
    internal MiniMaxH3TextEncoder.Result? Get(PromptEncodingKey key)
    {
        lock (_gate)
        {
            if (!_byKey.TryGetValue(key, out LinkedListNode<Entry>? node))
            {
                return null;
            }
            _recency.Remove(node);
            _recency.AddFirst(node);
            Entry hit = node.Value;
            Tensor states = new Tensor(hit.Shape, hit.DType);
            hit.Bytes.AsSpan().CopyTo(states.AsSpan<byte>());
            return new MiniMaxH3TextEncoder.Result { HiddenStates = states, TagRuns = hit.TagRuns };
        }
    }

    /// <summary>Stores a host copy of <paramref name="result"/> under <paramref name="key"/> as the most recently used
    /// entry, replacing any entry with that key, then evicts from the least recently used end until both caps hold.
    /// Returns false, storing nothing and evicting nothing, when the result alone exceeds the byte cap.</summary>
    /// <remarks>Reads the states through the host view, which waits for any device copy, so call it after the encoder's
    /// stream has been synced.</remarks>
    internal bool Put(PromptEncodingKey key, MiniMaxH3TextEncoder.Result result)
    {
        Tensor states = result.HiddenStates;
        long size = Tensor.ComputeByteSize(states.Shape, states.DType);
        if (size > _maxBytes)
        {
            return false;
        }
        byte[] bytes = states.AsReadOnlySpan<byte>().ToArray();
        Entry entry = new Entry(key, bytes, states.DType, states.Shape, result.TagRuns.ToArray());
        lock (_gate)
        {
            if (_byKey.Remove(key, out LinkedListNode<Entry>? old))
            {
                _recency.Remove(old);
                _bytes -= old.Value.Bytes.Length;
            }
            _byKey[key] = _recency.AddFirst(entry);
            _bytes += bytes.Length;
            while (_byKey.Count > _maxEntries || _bytes > _maxBytes)
            {
                LinkedListNode<Entry> oldest = _recency.Last!;
                _recency.RemoveLast();
                _byKey.Remove(oldest.Value.Key);
                _bytes -= oldest.Value.Bytes.Length;
            }
            return true;
        }
    }
}
