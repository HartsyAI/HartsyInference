using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The loaded codecs of a Duo pipeline: a factory for each stream decoder, which every run builds fresh, and the codec weights to
/// keep resident while a run decodes. <see cref="ReferenceEncoder"/> is the video VAE's encoder half, which encodes a portrait into the reference
/// rows; null when the VAE file carries no encoder, and then only a run folder with encoded rows can run.</summary>
internal sealed record DuoCodecs(Func<IBackend, DuoVideoStreamDecoder> Video, Func<IBackend, DuoAudioStreamDecoder> Audio,
    Func<IEnumerable<Tensor>> Weights)
{
    public MiniMaxH3VideoVaeEncoder? ReferenceEncoder { get; init; }
}
