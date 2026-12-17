using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

// Colour conversions of pixel tensors a denoise loop keeps on the device.
public partial interface IBackend
{
    /// <summary>Moves every pixel of a normalized OKLab tensor into the sRGB gamut: undo <paramref name="normalization"/>, clip the linear
    /// sRGB components to 0..1 (<see cref="OkLab.ClipToSrgbGamut"/>), and normalize again. F32, planar <c>[3, ...]</c> or
    /// <c>[1, 3, ...]</c>, output of the input's shape and not overlapping it. Contract: <c>docs/BACKEND_OPS.md</c>;
    /// <see cref="OkLabGamutReference"/> is its executable form.</summary>
    void ClipOkLabGamut(Tensor output, Tensor input, in OkLabNormalization normalization) => OkLabGamutReference.Apply(output, input, normalization);
}
