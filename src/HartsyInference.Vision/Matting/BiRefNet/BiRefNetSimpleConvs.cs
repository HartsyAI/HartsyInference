using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream <c>SimpleConvs</c> (the image-patch injection blocks): 3×3 conv to 64 channels, then 3×3 conv to the
/// output width, with no normalization or activation between them.</summary>
internal sealed unsafe class BiRefNetSimpleConvs
{
    private Tensor? _w1, _b1, _wOut, _bOut;

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, BiRefNetWeights weights)
    {
        _w1 = weights.Take(w[$"{prefix}.conv1.weight"]);
        _b1 = weights.Take(w[$"{prefix}.conv1.bias"]);
        _wOut = weights.Take(w[$"{prefix}.conv_out.weight"]);
        _bOut = weights.Take(w[$"{prefix}.conv_out.bias"]);
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        Tensor mid = BiRefNetOps.Conv(backend, x, _w1!, _b1, pad: 1);
        Tensor output = BiRefNetOps.Conv(backend, mid, _wOut!, _bOut, pad: 1);
        mid.Dispose();
        return output;
    }
}
