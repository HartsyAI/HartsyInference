namespace HartsyInference.ModelAssets.Tflite;

/// <summary>Affine quantization parameters of a TFLite tensor.</summary>
/// <param name="scales">Per-tensor (one entry) or per-channel scales.</param>
/// <param name="zeroPoints">Zero points, one per scale.</param>
/// <param name="quantizedDimension">The channel axis for per-channel parameters.</param>
public sealed class TfliteQuantization(IReadOnlyList<float> scales, IReadOnlyList<long> zeroPoints,
    int quantizedDimension)
{
    /// <summary>Per-tensor or per-channel scales.</summary>
    public IReadOnlyList<float> Scales { get; } = scales;

    /// <summary>Zero points, one per scale.</summary>
    public IReadOnlyList<long> ZeroPoints { get; } = zeroPoints;

    /// <summary>The channel axis for per-channel parameters.</summary>
    public int QuantizedDimension { get; } = quantizedDimension;
}
