using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Standard-normal noise that reproduces <c>torch.randn</c> on the CPU after <c>torch.manual_seed</c>. The generator itself is
/// <see cref="TorchCpuRandn"/> in the core project, shared with the audio front ends; this type keeps the diffusion call sites' name and shape.
/// Counts from 1 to 15 are refused: torch takes a different serial path below 16 float32 elements and the port does not implement it.</summary>
public static class TorchCompatibleNoise
{
    /// <summary>Noise for <paramref name="shape"/> from <paramref name="seed"/>, as <c>torch.randn(shape, dtype=float32)</c>
    /// after <c>torch.manual_seed(seed)</c> would fill it. The caller disposes the tensor.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The shape holds 1 to 15 elements.</exception>
    public static Tensor Randn(TensorShape shape, long seed) => TorchCpuRandn.Randn(shape, seed);

    /// <summary>One seeded generator that keeps its state between draws, as a <c>torch.Generator</c> passed to several <c>torch.randn</c> calls does: each
    /// draw continues the Mersenne Twister stream where the last one stopped. A sampler that draws a noise tensor per chunk from one generator (MovieRoll's
    /// rolling loop) matches the reference only through this; reseeding per draw (<see cref="Randn(TensorShape, long)"/>) gives different noise from the
    /// second draw on.</summary>
    public sealed class Stream
    {
        private readonly TorchCpuRandn.Stream _stream;

        /// <summary>A generator seeded as <c>torch.Generator().manual_seed(seed)</c>.</summary>
        public Stream(long seed) => _stream = new TorchCpuRandn.Stream(seed);

        /// <summary>The next noise tensor of <paramref name="shape"/> from the stream, as <c>torch.randn(shape, generator=g, dtype=float32)</c>. The caller disposes it.</summary>
        /// <exception cref="ArgumentOutOfRangeException">The shape holds 1 to 15 elements.</exception>
        public Tensor Randn(TensorShape shape) => _stream.Randn(shape);
    }
}
