using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>A BiRefNet generation: the same image in and the same logit map out, whatever is between them.</summary>
internal interface IBiRefNetNetwork : IDisposable
{
    /// <summary>Loads the dictionary <c>BiRefNetCheckpointConverter</c> returns.</summary>
    void LoadWeights(IReadOnlyDictionary<string, Tensor> converted);

    /// <summary>Maps a normalized <c>[1,3,H,W]</c> image (H and W multiples of 32) to logits <c>[1,1,H,W]</c>.</summary>
    /// <param name="tap">Receives each stage's output by the reference dump's name; the tensor is only valid during the call.</param>
    Tensor Forward(IBackend backend, Tensor image, Action<string, Tensor>? tap = null);
}
