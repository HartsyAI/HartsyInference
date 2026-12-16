namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One named metadata entry of a TFLite model.</summary>
/// <param name="Name">The metadata name, such as <c>min_runtime_version</c>.</param>
/// <param name="BufferIndex">The buffer that holds the metadata bytes.</param>
public readonly record struct TfliteMetadata(string Name, int BufferIndex);
