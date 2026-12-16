using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Recipes;

/// <summary>A constructed, ready-to-run pipeline for one architecture family. Owns the loaded components (transformer,
/// text encoders, VAE) and drives that family's bespoke encode + denoise + decode. Cached per loaded model and reused
/// across requests; disposed when the model is evicted.</summary>
public interface IRecipePipeline : IDisposable
{
    /// <summary>Generates one image for <paramref name="request"/> at the resolved <paramref name="settings"/>,
    /// reporting step progress.</summary>
    ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel);

    /// <summary>The size of an image whose request names neither side, when it follows from the request's input images; null leaves it to the
    /// family's <see cref="ImageDefaults"/>. A client that always sends a size (SwarmUI does) has to send the input image's own size to get it.</summary>
    (int Width, int Height)? DefaultSize(ImageRequest request) => null;
}
