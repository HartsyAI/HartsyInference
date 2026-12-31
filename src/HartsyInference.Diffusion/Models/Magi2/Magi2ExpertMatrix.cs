using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Reads a single routed MAGI-2 matrix at a time. The caller owns the shard set and each returned copy.</summary>
internal sealed class Magi2ExpertMatrix
{
    /// <summary>Independent routing heads per transformer layer.</summary>
    internal const int HeadCount = 16;

    /// <summary>Local expert ids restart at zero in each head.</summary>
    internal const int ExpertsPerHead = 256;

    /// <summary>Total routed experts per layer.</summary>
    internal const int Slots = HeadCount * ExpertsPerHead;

    /// <summary>Weights per relative scale.</summary>
    internal const int ScaleGroup = 16;

    /// <summary>Columns per orthogonal rotation.</summary>
    internal const int RotationGroup = 256;

    /// <summary>Width of a routed token after the split projection.</summary>
    internal const int HeadWidth = 8192 / HeadCount;

    /// <summary>Hidden width of one expert.</summary>
    internal const int Intermediate = 2048;

    private readonly ShardedSafeTensorSet _source;
    private readonly string _key;
    private readonly TensorShape _shape;
    private readonly long _stride;
    private readonly string? _relative;
    private readonly string? _channel;
    private readonly string? _codebook;

    /// <summary>Validate the stored matrix dimensions and scalar type before any payload reads.</summary>
    internal Magi2ExpertMatrix(ShardedSafeTensorSet source, string key, int rows, int columns, DType dtype, bool packed = false)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        if (packed)
        {
            if (dtype != DType.I8 || columns % (RotationGroup / 2) != 0)
                throw new InvalidDataException($"Invalid MAGI-2 W4A8 storage for '{key}'.");
            _relative = key + ".weight_s_rel";
            _channel = key + ".weight_s_channel";
            _codebook = key + ".weight_codebook";
            Require(source, _relative, new TensorShape(Slots, rows, columns * 2 / ScaleGroup), DType.F8E4M3);
            Require(source, _channel, new TensorShape(Slots, rows), DType.F32);
            Require(source, _codebook, new TensorShape(16), DType.F32);
            ValidateDescriptor(source, key + ComfyQuantDescriptor.Suffix);
            key += ".weight";
        }
        Require(source, key, new TensorShape(Slots, rows, columns), dtype);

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

    internal bool Packed => _relative is not null;

    /// <summary>Return a caller-owned dense BF16 expert for reference execution.</summary>
    internal Tensor ReadBf16(int head, int expert)
    {
        if (_relative is null)
        {
            if (_source.Inventory[_key].DType != DType.BF16)
                throw new InvalidOperationException($"No MAGI-2 decoder bound for '{_key}'.");
            return Read(head, expert);
        }

        using Tensor packed = Read(head, expert);
        return Decode(packed, head, expert, null);
    }

    internal Tensor Decode(Tensor packed, int head, int expert, IBackend? backend)
    {
        long row = ByteOffset(head, expert, _shape[0]);
        return DecodeRows(_source, packed, row, _relative!, _channel!, _codebook!, backend);
    }

    /// <summary>Read companion scales for the same flattened rows as the packed codes.</summary>
    internal static Tensor DecodeRows(ShardedSafeTensorSet source, Tensor packed, long row,
        string relativeKey, string channelKey, string codebookKey, IBackend? backend)
    {
        int rows = checked((int)packed.Shape[0]);
        int groups = checked((int)packed.Shape[1] * 2 / ScaleGroup);
        using Tensor relative = source.ReadCopy(relativeKey, checked(row * groups), new TensorShape(rows, groups));
        using Tensor channel = source.ReadCopy(channelKey, checked(row * sizeof(float)), new TensorShape(rows));
        using Tensor codebook = source.ReadTensor(codebookKey);
        if (backend is { SupportsW4A8ConvRot: true })
            return backend.DecodeW4A8ConvRot(packed, relative, channel, codebook);
        return W4A8ConvRotCodec.DequantToBf16(packed, relative, channel, codebook, null,
            ScaleGroup, RotationGroup, roundToNearestEven: true);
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
        return packed
            ? new Magi2ExpertMatrix(source, key, rows, columns / 2, DType.I8, packed: true)
            : new Magi2ExpertMatrix(source, key, rows, columns, DType.BF16);
    }

    /// <summary>Check the exact shape and storage type before reading a projection.</summary>
    internal static void Require(ShardedSafeTensorSet source, string key, TensorShape shape, DType dtype)
    {
        if (!source.Inventory.TryGetValue(key, out TensorLocation? location))
            throw new InvalidDataException($"Missing MAGI-2 expert tensor '{key}' in {source.Source}.");
        if (location.Shape != shape || location.DType != dtype)
            throw new InvalidDataException($"Expected '{key}' {shape} {dtype}, found {location.Shape} {location.DType}.");
    }

    /// <summary>Validate the published W4A8 descriptor for a dense matrix or a routed bank.</summary>
    internal static void ValidateDescriptor(ShardedSafeTensorSet source, string key, bool bank = true)
    {
        if (!source.Inventory.TryGetValue(key, out TensorLocation? info) || info.DType != DType.U8 ||
            info.Shape.Rank != 1 || info.ByteLength is <= 0 or > 4096)
            throw new InvalidDataException($"Missing or invalid MAGI-2 descriptor '{key}'.");

        using Tensor data = source.ReadTensor(key);
        try
        {
            // This repack declares the rotation width without the generic convrot flag.
            using JsonDocument json = JsonDocument.Parse(data.AsReadOnlySpan<byte>().ToArray());
            JsonElement root = json.RootElement;
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("format", out JsonElement format) ||
                format.ValueKind != JsonValueKind.String || !format.ValueEquals(W4A8ConvRotCodec.Format) ||
                !Matches(root, "group_size", ScaleGroup) ||
                (bank ? !Matches(root, "num_experts", Slots) : root.TryGetProperty("num_experts", out _)) ||
                !Matches(root, "convrot_groupsize", RotationGroup) ||
                (root.TryGetProperty("convrot", out JsonElement enabled) && enabled.ValueKind != JsonValueKind.True))
                throw new InvalidDataException($"Unsupported MAGI-2 quantization in '{key}'.");
        }
        catch (JsonException error)
        {
            throw new InvalidDataException($"Invalid JSON in MAGI-2 descriptor '{key}'.", error);
        }
    }

    private static bool Matches(JsonElement root, string name, int expected) =>
        root.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number &&
        value.TryGetInt32(out int actual) && actual == expected;
}
