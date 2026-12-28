namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Known simultaneous private host buffers for a video clip. A null cache size means the executor
/// chooses whether to keep the rows on the device after placing the model.</summary>
public sealed record HostVideoBudget(int PixelFrames, int LatentFrames, long? FrameCacheBytes, long OutputPeakBytes, long PromptEmbeddingBytes)
{
    /// <summary>Retained CPU input planes for the causal pixel decoder.</summary>
    public long DecoderHistoryBytes { get; init; }

    /// <summary>Minimum live bytes during rollout, excluding already loaded components and additional workspace.</summary>
    public long RequiredBytes => checked((FrameCacheBytes ?? 0) + OutputPeakBytes + DecoderHistoryBytes + PromptEmbeddingBytes);
}
