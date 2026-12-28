namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Known simultaneous allocations on the CPU. Decoder and source-resolution output phases
/// do not overlap. Both exclude the already supplied images and the checkpoint's file mapping.</summary>
/// <param name="Views">Number of images processed together.</param>
/// <param name="ProcessedWidth">Width after preprocessing.</param>
/// <param name="ProcessedHeight">Height after preprocessing.</param>
/// <param name="TensorBytes">Known coexisting CPU tensors during decoding, excluding weights.</param>
/// <param name="DecoderBytes">Decoder minimum including convolution scratch.</param>
/// <param name="OutputBytes">Minimum for resizing predictions and building the source-size previews.</param>
/// <param name="RequiredBytes">Incremental private bytes, including uncached weight copies.</param>
public sealed record VisionWorkspaceBudget(int Views, int ProcessedWidth, int ProcessedHeight, long TensorBytes,
    long DecoderBytes, long OutputBytes, long RequiredBytes)
{
    /// <summary>Interpolated position storage retained during this request, independent of view count.</summary>
    public long PositionBytes { get; init; }

    /// <summary>True when a warm grid supplies those positions without a new allocation.</summary>
    public bool PositionsReused { get; init; }

    /// <summary>The larger of the known phase minima.</summary>
    public long WorkspaceBytes => Math.Max(DecoderBytes, OutputBytes);

    /// <summary>Phase with the larger known minimum.</summary>
    public string Phase => DecoderBytes >= OutputBytes ? "depth decoding" : "source-size preview";
}
