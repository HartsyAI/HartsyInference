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

    /// <summary>The options <c>DuoRepack quantize</c> takes: <c>--group</c> (default 256) and <c>--full-precision</c> (<c>none</c>, the default, or a
    /// comma list of block linears). Layer names are checked by <see cref="DuoQuantizer.QuantizeMerged"/>.</summary>
    /// <exception cref="ArgumentException">The group is not an integer.</exception>
    public static DuoQuantizeOptions FromArguments(string? group, string? fullPrecision)
    {
        int size = int.TryParse(group ?? "256", System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int parsed)
            ? parsed : throw new ArgumentException($"--group must be a whole number, not '{group}'.", nameof(group));
        string layers = fullPrecision ?? "none";
        return new DuoQuantizeOptions
        {
            GroupSize = size,
            FullPrecision = layers == "none" ? [] : layers.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
        };
    }
}
