namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>What a reader may accept before it allocates anything: a blob is checked against these first.</summary>
/// <param name="MaxBytes">Largest whole blob.</param>
/// <param name="MaxHeaderBytes">Largest JSON header.</param>
/// <param name="MaxTensors">Most arrays.</param>
public readonly record struct SafeTensorsBlobLimits(long MaxBytes, long MaxHeaderBytes = 1 << 20, int MaxTensors = 64);

