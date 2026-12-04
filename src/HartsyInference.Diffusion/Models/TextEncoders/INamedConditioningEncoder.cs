using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>A text encoder whose conditioning is several named streams, each its own tensor, for a diffusion model that consumes more than
/// one stream (Ming-Image: a <c>connector</c> stream and a <c>directvlm</c> stream). The sibling of <see cref="IFinalHiddenStateEncoder"/> for
/// that case. The engine supplies the implementation; the diffusion pipelines see only this interface.</summary>
public interface INamedConditioningEncoder
{
    /// <summary>The stream names <see cref="Encode"/> returns, in a fixed order.</summary>
    IReadOnlyList<string> StreamNames { get; }

    /// <summary>Encodes the prompts into every named stream. Each stream is batch-first F32 with one row per prompt. Shapes (Ming-Image):
    /// <c>"connector"</c> <c>[B, 256, 2560]</c>, the Qwen2.5 connector output after <c>proj_out</c> (no L2 normalisation); <c>"directvlm"</c>
    /// <c>[B, L, 3840]</c>, where <c>L</c> is the longest prompt's cut length and shorter prompts are padded with zero-input rows (their projected
    /// value is the bias). A prompt's own cut length is not returned by this interface; the stream's zero-padded rows are the padding. The returned
    /// tensors belong to the encoder and stay valid until the next <see cref="Encode"/> or until the encoder is disposed; the caller must not dispose them.</summary>
    IReadOnlyDictionary<string, Tensor> Encode(IBackend backend, IReadOnlyList<string> prompts);

    /// <summary>Every weight the encoder may place on the backend, so the pipeline can free them after encoding.</summary>
    IEnumerable<Tensor> EnumerateWeights();
}
