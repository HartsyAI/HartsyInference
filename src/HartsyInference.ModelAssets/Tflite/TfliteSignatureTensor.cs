namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One named input or output of a TFLite signature.</summary>
/// <param name="Name">The signature-level name.</param>
/// <param name="TensorIndex">The tensor index inside the signature's subgraph.</param>
public readonly record struct TfliteSignatureTensor(string Name, int TensorIndex);
