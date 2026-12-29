using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Reads a single routed MAGI-2 matrix at a time. The caller owns the shard set and each returned copy.</summary>
internal sealed class Magi2ExpertMatrix
{
    private const int HeadCount = 16;
    private const int ExpertsPerHead = 256;
    private const int HeadWidth = 8192 / HeadCount;
    private const int Intermediate = 2048;

    private readonly ShardedSafeTensorSet _source;
    private readonly string _key;
    private readonly TensorShape _shape;
    private readonly long _stride;

    /// <summary>Validate the stored matrix dimensions and scalar type before any payload reads.</summary>
    internal Magi2ExpertMatrix(ShardedSafeTensorSet source, string key, int rows, int columns, DType dtype)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.Inventory.TryGetValue(key, out TensorLocation? location))
            throw new InvalidDataException($"Missing MAGI-2 expert tensor '{key}' in {source.Source}.");

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        TensorShape expected = new(HeadCount * ExpertsPerHead, rows, columns);
        if (location.Shape != expected || location.DType != dtype)
            throw new InvalidDataException($"Expected '{key}' {expected} {dtype}, found {location.Shape} {location.DType}.");

        _source = source;
        _key = key;
        _shape = new TensorShape(rows, columns);
        _stride = dtype.ComputeByteCount(_shape.ElementCount);
    }

    /// <summary>Bind the gate and up projections, stacked along the row axis.</summary>
    internal static Magi2ExpertMatrix GateUp(ShardedSafeTensorSet source, int layer, bool packed) =>
        Bind(source, layer, "W_gate_up", 2 * Intermediate, HeadWidth, packed);

    /// <summary>Bind the projection back into the routing head.</summary>
    internal static Magi2ExpertMatrix Down(ShardedSafeTensorSet source, int layer, bool packed) =>
        Bind(source, layer, "W_down", HeadWidth, Intermediate, packed);

    /// <summary>Read raw BF16 values or packed W4 bytes. Scales and codebooks are separate tensors.</summary>
    internal Tensor Read(int head, int expert)
    {
        long offset = ByteOffset(head, expert, _stride);
        return _source.ReadCopy(_key, offset, _shape);
    }

    /// <summary>Compute the relative offset in the head-major expert bank.</summary>
    internal static long ByteOffset(int head, int expert, long stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(head);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(head, HeadCount);
        ArgumentOutOfRangeException.ThrowIfNegative(expert);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(expert, ExpertsPerHead);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        return checked((head * ExpertsPerHead + expert) * stride);
    }

    private static Magi2ExpertMatrix Bind(ShardedSafeTensorSet source, int layer, string projection,
        int rows, int columns, bool packed)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(layer, 2);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(layer, 37);
        string key = $"block.layers.{layer}.mlp.moe_mlp.{projection}";
        if (!packed)
            return new Magi2ExpertMatrix(source, key, rows, columns, DType.BF16);

        ArgumentNullException.ThrowIfNull(source);
        key += ".weight";
        DType storage = source.Inventory.TryGetValue(key, out TensorLocation? entry) && entry.DType == DType.I8
            ? DType.I8 : DType.U8;
        return new Magi2ExpertMatrix(source, key, rows, columns / 2, storage);
    }
}
