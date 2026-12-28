using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream <c>BasicDecBlk</c> in eval mode: 3×3 conv → BN → ReLU → deformable ASPP (64 channels) → 3×3 conv → BN.
/// Both BatchNorms are folded into their convs at load.</summary>
internal sealed unsafe class BiRefNetBasicDecBlk
{
    private const float BatchNormEps = 1e-5f;

    private readonly BiRefNetAspp _aspp = new();
    private Tensor? _inW, _inB, _outW, _outB;

    /// <summary>Loads <c>{prefix}.conv_in/bn_in</c>, <c>{prefix}.dec_att.*</c> and <c>{prefix}.conv_out/bn_out</c>.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, BiRefNetWeights weights)
    {
        (_inW, _inB) = weights.Fold(w, $"{prefix}.conv_in", $"{prefix}.bn_in", BatchNormEps);
        (_outW, _outB) = weights.Fold(w, $"{prefix}.conv_out", $"{prefix}.bn_out", BatchNormEps);
        _aspp.LoadWeights(w, $"{prefix}.dec_att", weights);
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        Tensor convIn = BiRefNetOps.Conv(backend, x, _inW!, _inB, pad: 1);
        Tensor act = BiRefNetOps.Relu(backend, convIn);
        convIn.Dispose();
        Tensor attended = _aspp.Forward(backend, act);
        act.Dispose();
        Tensor output = BiRefNetOps.Conv(backend, attended, _outW!, _outB, pad: 1);
        attended.Dispose();
        return output;
    }
}
