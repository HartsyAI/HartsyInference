using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The loaded codecs of a Duo pipeline: a factory for each stream decoder, which every run builds fresh, and each decoder's weights, which a
/// run places on the device only around that decoder's calls. <see cref="ReferenceEncoder"/> is the video VAE's encoder half, which encodes a portrait
/// into the reference rows; null when the VAE file carries no encoder, and then only a run folder with encoded rows can run.</summary>
internal sealed record DuoCodecs(Func<IBackend, DuoVideoStreamDecoder> Video, Func<IBackend, DuoAudioStreamDecoder> Audio,
    Func<IEnumerable<Tensor>> VideoWeights, Func<IEnumerable<Tensor>> AudioWeights)
{
    public MiniMaxH3VideoVaeEncoder? ReferenceEncoder { get; init; }

    /// <summary>Device bytes the largest decode of a <c>width</c> x <c>height</c> run holds beside the codec weights; null counts none.</summary>
    public Func<int, int, long>? DecodeBytes { get; init; }

    /// <summary>Both decoders' weights.</summary>
    public IEnumerable<Tensor> Weights() => VideoWeights().Concat(AudioWeights());

    /// <summary>The weights of the decoder <paramref name="kind"/>.</summary>
    public IEnumerable<Tensor> WeightsOf(DuoCodecKind kind) => kind == DuoCodecKind.Video ? VideoWeights() : AudioWeights();

    /// <summary>Bytes of the larger decoder's weights: what one placement holds, since each decoder is placed on its own.</summary>
    public long PlacedBytes() => Math.Max(Bytes(VideoWeights()), Bytes(AudioWeights()));

    /// <summary>The smaller decoder's weights: what an audio decode places beside a resident video decoder.</summary>
    public long OtherBytes() => Math.Min(Bytes(VideoWeights()), Bytes(AudioWeights()));

    /// <summary>Bytes of the largest single codec weight: what a decode that uploads its weights per call holds of them at once.</summary>
    public long LargestWeightBytes() => Weights().Select(ByteCount).DefaultIfEmpty(0).Max();

    private static long Bytes(IEnumerable<Tensor> weights) => weights.Sum(ByteCount);

    private static long ByteCount(Tensor t) => t.DType.ComputeByteCount(t.ElementCount);
}
