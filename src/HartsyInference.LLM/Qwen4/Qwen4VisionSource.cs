using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The merged feature rows of one image: <paramref name="Rows"/> is <c>[Tokens, Hidden]</c> host F32 in the text hidden width,
/// and <paramref name="Grid"/> is the merged grid the image's M-RoPE positions come from.</summary>
public sealed record Qwen4ImageFeatures(float[] Rows, int Tokens, int Hidden, MRopeImageGrid Grid);

/// <summary>A Qwen4 vision tower behind the splice. Each implementation sits beside the tower it wraps (the GGUF mmproj in LLM, the
/// safetensors tower in Engine), so the splice itself depends on neither.</summary>
public interface IQwen4VisionEncoder : IDisposable
{
    /// <summary>Encodes one image given as F32 RGB <c>[3, H, W]</c> with values in <c>[0, 1]</c>.</summary>
    Qwen4ImageFeatures Encode(IBackend backend, Tensor rgb);
}

/// <summary>The Qwen3-VL merger GGUF tower (<see cref="Qwen3VlEncoder"/>) as a Qwen4 vision source. Its resize is the aspect-preserving one of the
/// GGUF path, so the grid is read from the resized pixels. Not exercised by a fixture yet: the tiny Qwen4 GGUF writer emits no vision.</summary>
public sealed class Qwen4Qwen3VlVision : IQwen4VisionEncoder
{
    private readonly Qwen3VlEncoder _encoder;

    /// <summary>Takes ownership of <paramref name="encoder"/>.</summary>
    public Qwen4Qwen3VlVision(Qwen3VlEncoder encoder) => _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));

    /// <inheritdoc />
    public unsafe Qwen4ImageFeatures Encode(IBackend backend, Tensor rgb)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (rgb.Shape.Rank != 3 || rgb.Shape[0] != 3)
            throw new ArgumentException($"Expected RGB [3, H, W], got {rgb.Shape}.", nameof(rgb));
        int h = (int)rgb.Shape[1], w = (int)rgb.Shape[2];
        byte[] interleaved = new byte[h * w * 3];
        float* src = (float*)rgb.DataPointer;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int c = 0; c < 3; c++)
                    interleaved[(y * w + x) * 3 + c] = (byte)Math.Clamp(MathF.Round(src[(c * h + y) * w + x] * 255f), 0f, 255f);

        using Tensor px = _encoder.PreprocessImage(interleaved, w, h);
        MRopeImageGrid grid = Qwen3VlEncoder.MergedGrid(px, _encoder.PatchSize, _encoder.Merge);
        using Tensor merged = _encoder.Encode(backend, px);
        backend.Sync();
        int tokens = (int)merged.Shape[1], hidden = (int)merged.Shape[2];
        float[] rows = merged.AsReadOnlySpan<float>().ToArray();
        return new Qwen4ImageFeatures(rows, tokens, hidden, grid);
    }

    /// <inheritdoc />
    public void Dispose() => _encoder.Dispose();
}
