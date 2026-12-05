using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>The result of one <see cref="INamedConditioningEncoder.Encode"/> call: each named stream as a batch-first tensor, and for each stream
/// the length of every prompt along its row axis.</summary>
/// <param name="Streams">The stream tensors by name. The encoder owns them (see <see cref="INamedConditioningEncoder.Encode"/>).</param>
/// <param name="Lengths">Per stream, one entry per prompt: the number of that prompt's own rows. Rows at or past a prompt's length are batch padding
/// (the stream is padded to the batch maximum) and must be masked by the consumer; they are not upstream content.</param>
public sealed record NamedConditioning(
    IReadOnlyDictionary<string, Tensor> Streams,
    IReadOnlyDictionary<string, IReadOnlyList<int>> Lengths);

/// <summary>A text encoder whose conditioning is several named streams, each its own tensor, for a diffusion model that consumes more than
/// one stream (Ming-Image: a <c>connector</c> stream and a <c>directvlm</c> stream). The sibling of <see cref="IFinalHiddenStateEncoder"/> for
/// that case. The engine supplies the implementation; the diffusion pipelines see only this interface.</summary>
public interface INamedConditioningEncoder
{
    /// <summary>The stream names <see cref="Encode"/> returns, in a fixed order.</summary>
    IReadOnlyList<string> StreamNames { get; }

    /// <summary>Encodes the prompts into every named stream. Each stream is batch-first F32 with one row per prompt. Shapes (Ming-Image):
    /// <c>"connector"</c> <c>[B, 256, 2560]</c> with length 256 for every prompt, the Qwen2.5 connector output after <c>proj_out</c> (no L2
    /// normalisation); <c>"directvlm"</c> <c>[B, L, 3840]</c>, where <c>L</c> is the longest prompt's own length and each prompt's own length is
    /// reported in <see cref="NamedConditioning.Lengths"/>. A prompt's rows at or past its own length are batch padding: they carry the bias and
    /// must be masked, so a batched prompt matches the same prompt encoded alone on its first <c>L_i</c> rows. The returned tensors belong to the
    /// encoder and stay valid until the next <see cref="Encode"/> or until the encoder is disposed; the caller must not dispose them.</summary>
    NamedConditioning Encode(IBackend backend, IReadOnlyList<string> prompts);

    /// <summary>Every weight the encoder may place on the backend, so the pipeline can free them after encoding.</summary>
    IEnumerable<Tensor> EnumerateWeights();
}
