using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The BiRefNet network in eval mode (Swin encoder, squeeze block, decoder; every width is the checkpoint's). The encoder runs twice:
/// once on the image and once on its half-resolution copy, and each stage pair is concatenated on channels (the
/// upstream <c>mul_scl_ipt='cat'</c>). The three shallower stages are then resized to the deepest map and prepended to it
/// (<c>cxt_num=3</c>) before the squeeze block. Output is the raw logit map; the caller applies the sigmoid.</summary>
internal sealed class BiRefNetModel : IDisposable
{
    private readonly BiRefNetSwinBackbone _backbone = new();
    private readonly BiRefNetBasicDecBlk _squeeze = new();
    private readonly BiRefNetDecoder _decoder = new();
    private readonly BiRefNetWeights _weights = new();
    private int _disposed;

    /// <summary>Loads the converted checkpoint (see <c>BiRefNetCheckpointConverter</c>).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> converted)
    {
        ArgumentNullException.ThrowIfNull(converted);
        _backbone.LoadWeights(converted, _weights);
        _squeeze.LoadWeights(converted, "squeeze_module.0", _weights);
        _decoder.LoadWeights(converted, _weights);
    }

    /// <summary>Maps a normalized <c>[1,3,H,W]</c> image (H and W multiples of 32) to logits <c>[1,1,H,W]</c>.</summary>
    /// <param name="tap">Receives each stage's output by the reference dump's name; the tensor is only valid during the call.</param>
    public Tensor Forward(IBackend backend, Tensor image, Action<string, Tensor>? tap = null)
    {
        int h = (int)image.Shape[2], w = (int)image.Shape[3];
        if (h % 32 != 0 || w % 32 != 0)
            throw new ArgumentException($"BiRefNet input must have height and width divisible by 32; got {h}x{w}.", nameof(image));

        backend.PreloadWeights(_weights.Resident);
        Tensor[] full = _backbone.Forward(backend, image);
        Tensor half = BiRefNetOps.Resize(backend, image, h / 2, w / 2);
        Tensor[] small = _backbone.Forward(backend, half);
        half.Dispose();
        for (int s = 0; tap is not null && s < 4; s++)
        {
            tap($"bb_full_{s}", full[s]);
            tap($"bb_half_{s}", small[s]);
        }

        Tensor[] stages = new Tensor[4];
        for (int s = 0; s < 4; s++)
        {
            Tensor up = BiRefNetOps.Resize(backend, small[s], (int)full[s].Shape[2], (int)full[s].Shape[3]);
            stages[s] = BiRefNetOps.Concat(backend, full[s], up);
            up.Dispose(); full[s].Dispose(); small[s].Dispose();
        }

        Tensor deepest = stages[3];
        int gridH = (int)deepest.Shape[2], gridW = (int)deepest.Shape[3];
        Tensor c1 = BiRefNetOps.Resize(backend, stages[0], gridH, gridW);
        Tensor c2 = BiRefNetOps.Resize(backend, stages[1], gridH, gridW);
        Tensor c3 = BiRefNetOps.Resize(backend, stages[2], gridH, gridW);
        Tensor context = BiRefNetOps.Concat(backend, c1, c2, c3, deepest);
        c1.Dispose(); c2.Dispose(); c3.Dispose(); deepest.Dispose();

        Tensor squeezed = _squeeze.Forward(backend, context);
        context.Dispose();
        tap?.Invoke("squeeze_out", squeezed);

        Tensor logits = _decoder.Forward(backend, image, stages[0], stages[1], stages[2], squeezed, tap);
        squeezed.Dispose();
        stages[0].Dispose(); stages[1].Dispose(); stages[2].Dispose();
        return logits;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _weights.Dispose();
        GC.SuppressFinalize(this);
    }
}
