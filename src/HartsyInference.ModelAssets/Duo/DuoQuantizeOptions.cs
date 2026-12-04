namespace HartsyInference.ModelAssets.Duo;

/// <summary>Settings of <see cref="DuoQuantizer.QuantizeMerged"/>: the ConvRot group of the int8 rows and the block linears that keep a dense
/// product (stored unrotated int8 and dequantized on the device before the GEMM, so their activations are not quantized).</summary>
public sealed record DuoQuantizeOptions
{
    /// <summary>The ConvRot Hadamard group, a power of four that divides every rotated weight's input width; 256 is the published H3 image int8
    /// build's group.</summary>
    public int GroupSize { get; init; } = 256;

    /// <summary>Block linears, by their name under <c>blocks.N.</c> (<c>attn.qkv_proj</c>, <c>attn.out_proj</c>, <c>mlp.fc1</c>,
    /// <c>mlp.fc2</c>), stored unrotated with a full-precision descriptor. None by default, as in the published H3 image int8 build.</summary>
    public IReadOnlyList<string> FullPrecision { get; init; } = [];
}
