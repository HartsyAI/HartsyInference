namespace HartsyInference.LLM.Multimodal;

/// <summary>Immutable projector dimensions used for one image at a time. No pixel buffer is allocated during planning.</summary>
public readonly record struct Qwen3VlMemory(long Weights, int Patch, int Merge, long Heads, long Hidden, long Intermediate)
{
    /// <summary>Use the encoder's own resize and merged grid to count the image rows and estimate attention workspace.</summary>
    public (int Tokens, long Workspace) Project(int width, int height)
    {
        int factor = checked(Patch * Merge);
        (int h, int w) = VlmImagePreprocessor.SmartResize(height, width, factor, Qwen3VlEncoder.MinPixels, Qwen3VlEncoder.DefaultMaxPixels);
        int pixels = checked(h * w);
        Qwen3VlEncoder.CheckPatchBudget(pixels / checked(Patch * Patch));
        return (checked((h / factor) * (w / factor)), DeviceBytes(pixels) - Weights);
    }

    /// <summary>F32 weights, attention scores, mask and live MLP buffers.</summary>
    public long DeviceBytes(int pixels)
    {
        checked
        {
            long np = pixels / ((long)Patch * Patch);
            return Weights + (Heads + 1) * np * np * sizeof(float)
                + 12 * np * Math.Max(Intermediate, Hidden * Merge * Merge) * sizeof(float);
        }
    }
}
