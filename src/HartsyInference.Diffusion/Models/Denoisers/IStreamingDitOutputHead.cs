using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>An output head that can render a stream a few frames at a time, with its temporal context in a <see cref="CausalStreamCache"/>.</summary>
public interface IStreamingDitOutputHead : IDitOutputHead
{
    /// <summary><see cref="IDitOutputHead.Forward"/> for the frames that follow the ones <paramref name="cache"/> has seen. The new context is staged;
    /// the caller commits or discards it.</summary>
    /// <param name="cache">A cache over frame axis 2, used by this head alone.</param>
    /// <param name="contextFrames">How many of these frames, from the first, the next call follows; null for all of them. The later ones are
    /// rendered but leave no trace in the context.</param>
    Tensor ForwardStreaming(IBackend backend, Tensor hidden, Tensor timestepEmbedding, (int T, int H, int W) grid, CausalStreamCache cache,
        int? contextFrames = null);
}
