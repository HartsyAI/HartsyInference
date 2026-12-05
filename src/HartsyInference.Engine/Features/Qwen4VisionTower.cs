using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.LLM.Qwen4;

namespace HartsyInference.Engine.Features;

/// <summary>The Qwen4 vision source on the safetensors tower: <see cref="Qwen35VisionTower"/> (the Qwen3.5 ViT, found in the checkpoint's
/// <c>model.visual.*</c> or in a separate file), with its processor. It reuses the tower and its preprocessing; nothing is copied here.</summary>
public sealed class Qwen4VisionTower : IQwen4VisionEncoder
{
    private readonly Qwen35VisionTower _tower;
    private int _disposed;

    /// <summary>Takes ownership of <paramref name="tower"/>.</summary>
    public Qwen4VisionTower(Qwen35VisionTower tower) => _tower = tower ?? throw new ArgumentNullException(nameof(tower));

    /// <summary>The tower in the encoder's weights or in <paramref name="overridePath"/>, else null (see <see cref="Qwen35VisionTower.Resolve"/>).</summary>
    public static Qwen4VisionTower? Resolve(IReadOnlyDictionary<string, Tensor>? encoderWeights, string? overridePath, string? visionConfigJson)
    {
        Qwen35VisionTower? tower = Qwen35VisionTower.Resolve(encoderWeights, overridePath, visionConfigJson, "qwen4");
        return tower is null ? null : new Qwen4VisionTower(tower);
    }

    /// <inheritdoc />
    public Qwen4ImageFeatures Encode(IBackend backend, Tensor rgb)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(rgb);
        // The processor resizes to the tower's grid and normalizes the [0, 1] RGB, then lays out the patch rows the tower reads.
        (Tensor pixels, int gridT, int gridH, int gridW) = _tower.Processor.Preprocess(rgb);
        Qwen3VlVisionEncoder.VisionOutput output;
        backend.PreloadWeights(_tower.Encoder.EnumerateWeights());
        try
        {
            using (pixels)
            {
                output = _tower.Encoder.Forward(backend, pixels, gridT, gridH, gridW);
            }
            foreach (Tensor tap in output.DeepstackFeatures) tap?.Dispose();
            using Tensor merged = output.MergedTokens;
            backend.Sync();
            int tokens = output.NumMergedTokens;
            int hidden = (int)(merged.ElementCount / tokens);
            float[] rows = merged.AsReadOnlySpan<float>().ToArray();
            int merge = _tower.Config.SpatialMergeSize;
            return new Qwen4ImageFeatures(rows, tokens, hidden, new MRopeImageGrid(gridT, gridH / merge, gridW / merge));
        }
        finally
        {
            backend.FreeWeights(_tower.Encoder.EnumerateWeights());
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _tower.Dispose();
    }
}
