using HartsyInference.Audio.Layers;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>Reads depthformer tensors by name, checks each against <see cref="MagentaDepthformerCheckpoint.ExpectedShapes"/>, and
/// turns them into what the backend ops take: projections <c>[out, in]</c> in their stored dtype, norm and bias vectors and
/// host-read tables in F32. Every tensor it makes is added to the owner's list.</summary>
internal sealed class MagentaWeightReader
{
    private readonly Func<string, Tensor> _source;
    private readonly IReadOnlyDictionary<string, long[]> _expected;
    private readonly List<Tensor> _owned;

    public MagentaWeightReader(Func<string, Tensor> source, MagentaDepthformerConfig config, List<Tensor> owned)
    {
        _source = source;
        _expected = MagentaDepthformerCheckpoint.ExpectedShapes(config);
        _owned = owned;
    }

    /// <summary>A kernel stored <c>[in, out…]</c> as an <c>[out, in]</c> projection weight.</summary>
    public Tensor Kernel(string name)
    {
        Tensor stored = Read(name);
        long rows = stored.Shape[0];
        long columns = stored.ElementCount / rows;
        Tensor transposed = new(new TensorShape(columns, rows), stored.DType);
        Transpose(stored, transposed, rows, columns);
        return Own(transposed);
    }

    /// <summary>An output projection stored <c>[out, heads, headDim]</c> as an <c>[out, heads · headDim]</c> weight.</summary>
    public Tensor OutputKernel(string name)
    {
        Tensor stored = Read(name);
        Tensor copy = new(new TensorShape(stored.Shape[0], stored.ElementCount / stored.Shape[0]), stored.DType);
        stored.AsReadOnlySpan<byte>().CopyTo(copy.AsSpan<byte>());
        return Own(copy);
    }

    /// <summary>A vector or table in F32: a borrowed F32 tensor as it is, anything else widened.</summary>
    public Tensor Float(string name)
    {
        Tensor stored = Read(name);
        Tensor widened = WhisperOps.EnsureF32(stored);
        return ReferenceEquals(widened, stored) ? stored : Own(widened);
    }

    /// <summary>The attention sublayer under <paramref name="prefix"/>, with its sink logits when <paramref name="sinks"/>.</summary>
    public SandwichNormAttention Attention(string prefix, MagentaStackSpec spec, float eps, bool sinks, bool packQkv = false)
    {
        Tensor pre = Float(prefix + "pre_norm/scale"), post = Float(prefix + "post_norm/scale");
        Tensor query = Kernel(prefix + "attention/query_projection/kernel");
        Tensor key = Kernel(prefix + "attention/key_projection/kernel");
        Tensor value = Kernel(prefix + "attention/value_projection/kernel");
        Tensor? packed = null;
        bool canPack = packQkv && query.DType == key.DType && key.DType == value.DType;
        if (canPack)
        {
            packed = Own(TensorRowPacking.Concatenate(query, key, value));
            _owned.Remove(query); _owned.Remove(key); _owned.Remove(value);
            query.Dispose(); key.Dispose(); value.Dispose();
        }
        return new SandwichNormAttention(new SandwichNormAttention.Weights(pre, post, canPack ? null : query,
            canPack ? null : key, canPack ? null : value, OutputKernel(prefix + "output_projection/kernel"),
            sinks ? Float(prefix + "attention/sink_scalars") : null, packed), spec.Heads, spec.HeadDim, eps);
    }

    /// <summary>The feed-forward sublayer under <paramref name="prefix"/>.</summary>
    public SandwichNormFeedForward FeedForward(string prefix, MagentaStackSpec spec, float eps) =>
        new(new SandwichNormFeedForward.Weights(Float(prefix + "pre_norm/scale"), Float(prefix + "post_norm/scale"),
            Kernel(prefix + "ffn_layer1/kernel"), Float(prefix + "ffn_layer1/bias"), Kernel(prefix + "ffn_layer2/kernel"),
            Float(prefix + "ffn_layer2/bias")), spec.Hidden, eps);

    private Tensor Read(string name)
    {
        if (!_expected.TryGetValue(name, out long[]? shape))
            throw new InvalidOperationException($"'{name}' is not a Magenta RT depthformer tensor.");
        Tensor stored = _source(name);
        if (stored.Shape.Rank != shape.Length || Enumerable.Range(0, shape.Length).Any(i => stored.Shape[i] != shape[i]))
            throw new InvalidDataException($"'{name}' is {stored.Shape}; this configuration expects [{string.Join(", ", shape)}].");
        if (stored.DType != DType.F32 && stored.DType != DType.BF16 && stored.DType != DType.F16)
            throw new NotSupportedException($"'{name}' is {stored.DType}; the depthformer reads F32, BF16 or F16 tensors.");
        return stored;
    }

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    private static unsafe void Transpose(Tensor source, Tensor destination, long rows, long columns)
    {
        if (source.DType == DType.F32)
            Transpose((uint*)source.DataPointer, (uint*)destination.DataPointer, rows, columns);
        else
            Transpose((ushort*)source.DataPointer, (ushort*)destination.DataPointer, rows, columns);
    }

    private static unsafe void Transpose<T>(T* from, T* to, long rows, long columns) where T : unmanaged
    {
        // Tiles keep both the reads and the writes within a few cache lines; the kernels run to hundreds of megabytes.
        const int Tile = 32;
        for (long r0 = 0; r0 < rows; r0 += Tile)
        {
            long r1 = Math.Min(rows, r0 + Tile);
            for (long c0 = 0; c0 < columns; c0 += Tile)
            {
                long c1 = Math.Min(columns, c0 + Tile);
                for (long r = r0; r < r1; r++)
                {
                    for (long c = c0; c < c1; c++)
                        to[(c * rows) + r] = from[(r * columns) + c];
                }
            }
        }
    }
}
