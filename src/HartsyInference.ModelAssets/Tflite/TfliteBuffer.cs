namespace HartsyInference.ModelAssets.Tflite;

/// <summary>Where one TFLite buffer's bytes sit in the model file.</summary>
/// <param name="Offset">Absolute byte offset from the start of the file.</param>
/// <param name="Length">Byte length; 0 for a buffer without data (buffer 0 and every non-constant tensor).</param>
/// <param name="IsOutsideFlatBuffer">True when the buffer uses the large-model offset and size fields instead of an
/// inline data vector.</param>
/// <param name="HasDataField">True when the buffer declares data, even empty data (a constant with no elements).
/// </param>
public readonly record struct TfliteBuffer(long Offset, long Length, bool IsOutsideFlatBuffer,
    bool HasDataField = false);
