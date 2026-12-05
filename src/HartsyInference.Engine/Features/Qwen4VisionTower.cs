using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;

namespace HartsyInference.Engine.Features;

/// <summary>The Qwen4 vision tower on the safetensors checkpoint: <see cref="Qwen35VisionTower"/> (the Qwen3.5 ViT, found in the checkpoint's
/// <c>model.visual.*</c> or in a separate file) behind <see cref="IVlmImageEncoder"/>. The per-image encode is <see cref="Qwen35VisionTower.EncodeImage"/>,
/// the same one <c>Qwen35TextEncoder</c> runs; nothing is copied here.</summary>
/// <remarks>The input is F32 RGB <c>[1, 3, H, W]</c> in <c>[0, 1]</c> whose size the caller has already brought to the tower's grid (a multiple of
/// <c>patch · merge</c> inside the processor's bounds), so the processor's resize is a no-op and the grid is the input's.</remarks>
public sealed class Qwen4VisionTower : IVlmImageEncoder
{
    private static readonly float[] HalfMeanStd = [0.5f, 0.5f, 0.5f];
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
    public int TokensPerImage { get; private set; }

    /// <inheritdoc />
    public int ImageSize => 256;

    /// <inheritdoc />
    public float[] ImageMean => HalfMeanStd;

    /// <inheritdoc />
    public float[] ImageStd => HalfMeanStd;

    /// <inheritdoc />
    public string Family => "qwen4";

    /// <inheritdoc />
    public Tensor Encode(IBackend backend, Tensor pixelValues)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(pixelValues);
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[0] != 1 || pixelValues.Shape[1] != 3)
            throw new ArgumentException($"Expected RGB [1, 3, H, W], got {pixelValues.Shape}.", nameof(pixelValues));
        int h = (int)pixelValues.Shape[2], w = (int)pixelValues.Shape[3];
        (int sh, int sw) = _tower.Processor.SmartResize(h, w);
        if (sh != h || sw != w)
            throw new ArgumentException($"Image {h}x{w} is not on the tower's grid (it would resize to {sh}x{sw}); the caller resizes first.", nameof(pixelValues));

        Tensor rgb = pixelValues.Reshape(new TensorShape(3, h, w));
        backend.PreloadWeights(_tower.Encoder.EnumerateWeights());
        try
        {
            (Tensor tokens, _) = _tower.EncodeImage(backend, rgb);
            backend.Sync();
            int hidden = (int)tokens.Shape[tokens.Shape.Rank - 1];
            int count = (int)(tokens.ElementCount / hidden);
            TokensPerImage = count;
            return tokens.Reshape(new TensorShape(1, count, hidden));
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
