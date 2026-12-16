namespace HartsyInference.ModelAssets.Tflite;

/// <summary>Element sizes of <see cref="TfliteTensorType"/> values.</summary>
public static class TfliteTensorTypeExtensions
{
    /// <summary>Bits per element, or 0 for types without a fixed element size (string, resource, variant).</summary>
    public static int GetElementBits(this TfliteTensorType type) => type switch
    {
        TfliteTensorType.Float32 or TfliteTensorType.Int32 or TfliteTensorType.UInt32 => 32,
        TfliteTensorType.Float16 or TfliteTensorType.Int16 or TfliteTensorType.UInt16
            or TfliteTensorType.BFloat16 => 16,
        TfliteTensorType.Int64 or TfliteTensorType.UInt64 or TfliteTensorType.Float64
            or TfliteTensorType.Complex64 => 64,
        TfliteTensorType.Complex128 => 128,
        TfliteTensorType.UInt8 or TfliteTensorType.Int8 or TfliteTensorType.Bool
            or TfliteTensorType.Float8E4M3Fn or TfliteTensorType.Float8E5M2 => 8,
        TfliteTensorType.Int4 or TfliteTensorType.UInt4 => 4,
        TfliteTensorType.Int2 => 2,
        _ => 0
    };
}
