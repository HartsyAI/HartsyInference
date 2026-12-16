using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Numerics;

/// <summary>Standard-normal noise that reproduces <c>torch.randn</c> on the CPU after <c>torch.manual_seed</c>. The stream is
/// the same Mersenne Twister, the same 24-bit uniforms, and the same Box-Muller blocks of 16 (with the final block recomputed
/// when the count is not a multiple of 16). Values agree with torch to float32 rounding; torch's AVX2 path can differ from
/// libm in the last bit. Counts from 1 to 15 are refused: torch takes a different serial path below 16 float32 elements
/// and this port does not implement it. Used where a request's noise must match the PyTorch reference's for the same
/// seed. The shared owner: <c>TorchCompatibleNoise</c> in the diffusion project forwards here, and an audio front end that dithers like a
/// torch feature extractor draws from it directly.</summary>
public static class TorchCpuRandn
{
    /// <summary>Noise for <paramref name="shape"/> from <paramref name="seed"/>, as <c>torch.randn(shape, dtype=float32)</c>
    /// after <c>torch.manual_seed(seed)</c> would fill it. The caller disposes the tensor.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The shape holds 1 to 15 elements.</exception>
    public static Tensor Randn(TensorShape shape, long seed) => new Stream(seed).Randn(shape);

    /// <summary>One seeded generator that keeps its state between draws, as a <c>torch.Generator</c> passed to several <c>torch.randn</c> calls does: each
    /// draw continues the Mersenne Twister stream where the last one stopped. A sampler that draws a noise tensor per chunk from one generator (MovieRoll's
    /// rolling loop) matches the reference only through this; reseeding per draw (<see cref="Randn(TensorShape, long)"/>) gives different noise from the
    /// second draw on.</summary>
    public sealed class Stream
    {
        private readonly MersenneTwister19937 _rng;

        /// <summary>A generator seeded as <c>torch.Generator().manual_seed(seed)</c>.</summary>
        public Stream(long seed) => _rng = new MersenneTwister19937((uint)(seed & 0xFFFFFFFFL));

        /// <summary>The next noise tensor of <paramref name="shape"/> from the stream, as <c>torch.randn(shape, generator=g, dtype=float32)</c>. The caller disposes it.</summary>
        /// <exception cref="ArgumentOutOfRangeException">The shape holds 1 to 15 elements.</exception>
        public Tensor Randn(TensorShape shape)
        {
            Tensor noise = new Tensor(shape, DType.F32);
            try
            {
                Fill(noise.AsSpan<float>());
            }
            catch
            {
                noise.Dispose();
                throw;
            }
            return noise;
        }

        /// <summary>Fills <paramref name="values"/> with the next draw of that many elements, as <c>torch.randn(n, generator=g, dtype=float32)</c>.</summary>
        /// <exception cref="ArgumentOutOfRangeException">The span holds 1 to 15 elements.</exception>
        public void Fill(Span<float> values)
        {
            int count = values.Length;
            if (count is > 0 and < 16)
            {
                throw new ArgumentOutOfRangeException(nameof(values), count,
                    "torch takes a different serial path below 16 float32 elements and this port does not implement it.");
            }

            for (int i = 0; i < count; i++)
            {
                values[i] = NextUniform(_rng);
            }

            int blockEnd = count - 15;
            for (int i = 0; i < blockEnd; i += 16)
            {
                BoxMullerBlock(values.Slice(i, 16));
            }

            if (count % 16 != 0)
            {
                // torch redraws the final 16 values from the stream rather than reusing the ones above.
                Span<float> tail = values.Slice(count - 16, 16);
                for (int k = 0; k < 16; k++)
                {
                    tail[k] = NextUniform(_rng);
                }
                BoxMullerBlock(tail);
            }
        }
    }

    /// <summary>A uniform in [0, 1) from the top 24 bits of the next 32-bit output, as torch's float32 distribution.</summary>
    private static float NextUniform(MersenneTwister19937 rng) =>
        (rng.Next() & 0xFFFFFFu) * (1.0f / 16777216.0f);

    /// <summary>torch's <c>normal_fill_16</c>: pairs element j with j + 8 through Box-Muller, in float32.</summary>
    private static void BoxMullerBlock(Span<float> block)
    {
        for (int j = 0; j < 8; j++)
        {
            float u1 = 1.0f - block[j];
            float u2 = block[j + 8];
            float radius = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float theta = (float)(2.0 * Math.PI * u2);
            block[j] = radius * MathF.Cos(theta);
            block[j + 8] = radius * MathF.Sin(theta);
        }
    }

    /// <summary>The 32-bit Mersenne Twister (MT19937), seeded the way torch seeds its generator.</summary>
    private sealed class MersenneTwister19937
    {
        private const int StateSize = 624;
        private const int Period = 397;
        private readonly uint[] _state = new uint[StateSize];
        private int _next = StateSize;

        public MersenneTwister19937(uint seed)
        {
            _state[0] = seed;
            for (int i = 1; i < StateSize; i++)
            {
                uint previous = _state[i - 1];
                _state[i] = 1812433253u * (previous ^ (previous >> 30)) + (uint)i;
            }
        }

        public uint Next()
        {
            if (_next >= StateSize)
            {
                Twist();
            }

            uint y = _state[_next++];
            y ^= y >> 11;
            y ^= (y << 7) & 0x9D2C5680u;
            y ^= (y << 15) & 0xEFC60000u;
            y ^= y >> 18;
            return y;
        }

        private void Twist()
        {
            for (int i = 0; i < StateSize; i++)
            {
                uint y = (_state[i] & 0x80000000u) | (_state[(i + 1) % StateSize] & 0x7FFFFFFFu);
                _state[i] = _state[(i + Period) % StateSize] ^ (y >> 1) ^ ((y & 1u) != 0 ? 0x9908B0DFu : 0u);
            }
            _next = 0;
        }
    }
}
