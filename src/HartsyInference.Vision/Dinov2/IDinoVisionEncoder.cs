using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Dinov2;

/// <summary>Standalone image embeddings. Release device weights before disposing the encoder, then close its borrowed checkpoint.</summary>
internal interface IDinoVisionEncoder : IDisposable
{
    Dinov2Preset Preset { get; }
    IEnumerable<Tensor> EnumerateWeights();
    Tensor Encode(IBackend backend, Tensor pixels);
    void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "");
}
