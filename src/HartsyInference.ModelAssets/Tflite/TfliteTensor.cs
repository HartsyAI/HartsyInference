namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One tensor of a TFLite subgraph: its name, element type, shape and buffer reference.</summary>
public sealed class TfliteTensor
{
    /// <summary>Creates a tensor descriptor.</summary>
    public TfliteTensor(int index, string name, TfliteTensorType type, IReadOnlyList<int> shape,
        IReadOnlyList<int> shapeSignature, int bufferIndex, bool isVariable, bool hasRank,
        TfliteQuantization? quantization)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfNegative(bufferIndex);
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(shapeSignature);
        Index = index;
        Name = name;
        Type = type;
        Shape = shape;
        ShapeSignature = shapeSignature;
        BufferIndex = bufferIndex;
        IsVariable = isVariable;
        HasRank = hasRank;
        Quantization = quantization;
    }

    /// <summary>Position of the tensor in its subgraph's tensor list.</summary>
    public int Index { get; }

    /// <summary>The converter's tensor name; for JAX exports an op path, not a parameter name.</summary>
    public string Name { get; }

    /// <summary>Element type.</summary>
    public TfliteTensorType Type { get; }

    /// <summary>Static shape; empty for a scalar.</summary>
    public IReadOnlyList<int> Shape { get; }

    /// <summary>Shape with -1 for dynamic dimensions; empty when the file records none.</summary>
    public IReadOnlyList<int> ShapeSignature { get; }

    /// <summary>Index into the model's buffer table; buffer 0 is the empty sentinel.</summary>
    public int BufferIndex { get; }

    /// <summary>Whether the tensor is a mutable variable.</summary>
    public bool IsVariable { get; }

    /// <summary>Whether an empty <see cref="Shape"/> means rank 0 rather than unknown rank.</summary>
    public bool HasRank { get; }

    /// <summary>Quantization parameters, or null for an unquantized tensor.</summary>
    public TfliteQuantization? Quantization { get; }

    /// <summary>Product of the static shape (1 for a scalar), or -1 if any dimension is negative or the product
    /// overflows.</summary>
    public long ElementCount
    {
        get
        {
            long count = 1;
            foreach (int dimension in Shape)
            {
                if (dimension < 0)
                {
                    return -1;
                }
                if (dimension != 0 && count > long.MaxValue / dimension)
                {
                    return -1;
                }
                count *= dimension;
            }
            return count;
        }
    }

    /// <inheritdoc />
    public override string ToString() => $"{Index}:{Name} {Type}[{string.Join(',', Shape)}]";
}
