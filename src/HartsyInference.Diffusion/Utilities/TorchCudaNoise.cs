using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Standard-normal noise that reproduces <c>torch.randn(shape, generator=torch.Generator("cuda").manual_seed(seed), device="cuda", dtype=torch.float32)</c>: the
/// Philox4x32-10 counter generator with PyTorch's CUDA launch geometry and cuRAND's float Box-Muller (<c>curand_normal4</c>). Unlike <see cref="HartsyInference.Core.Numerics.TorchCompatibleNoise"/>
/// (the CPU generator), the values depend on the GPU: PyTorch launches <c>min(ceil(numel / 256), multiProcessorCount * maxThreadsPerMultiProcessor / 256)</c> blocks of 256 threads,
/// and element <c>i</c> of a draw is produced by thread <c>i mod N</c> (N = the launched threads) from the <c>(i / N) mod 4</c>-th output of its <c>(i / 4N)</c>-th Philox call, so a
/// tensor larger than the grid gets a different stream layout on a card with fewer multiprocessors. <see cref="Geometry"/> names that card.
/// <para>Checked against torch 2.7.1 on an RTX 3060 (28 multiprocessors, 1536 threads each): four shapes from 8,192 to 519,168 elements and a second draw from the same generator agree to
/// 2.3e-6 absolute (float32 rounding of the device's <c>sincosf</c> and <c>logf</c>). Other geometries are the same code with other numbers; none but the 3060's was compared with a real card.</para></summary>
public static class TorchCudaNoise
{
    private const int BlockSize = 256;
    private const int Unroll = 4;

    private const uint M0 = 0xD2511F53, M1 = 0xCD9E8D57, W0 = 0x9E3779B9, W1 = 0xBB67AE85;
    private const float TwoPow32Inv = 2.3283064365386963e-10f;
    private const float TwoPow32InvHalf = 1.1641532182693481e-10f;
    private const float TwoPow32Inv2Pi = 1.4629180792671596e-9f;
    private const float TwoPow32Inv2PiHalf = 7.314590396335798e-10f;

    /// <summary>The two numbers of a CUDA device that decide torch's noise layout.</summary>
    public readonly record struct Geometry(int MultiProcessorCount, int MaxThreadsPerMultiProcessor);

    /// <summary>Noise for <paramref name="shape"/> as the first draw of a generator seeded with <paramref name="seed"/> on a card of <paramref name="geometry"/>. The caller disposes the tensor.</summary>
    public static Tensor Randn(TensorShape shape, long seed, Geometry geometry) => new Stream(seed, geometry).Randn(shape);

    /// <summary>One seeded <c>torch.Generator("cuda")</c>: each draw continues the Philox counter where the last stopped, as torch's per-generator offset does.</summary>
    public sealed class Stream
    {
        private readonly ulong _seed;
        private readonly Geometry _geometry;
        private ulong _offset;

        /// <summary>A generator after <c>manual_seed(seed)</c> on a card of <paramref name="geometry"/>.</summary>
        public Stream(long seed, Geometry geometry)
        {
            if (geometry.MultiProcessorCount <= 0 || geometry.MaxThreadsPerMultiProcessor < BlockSize)
                throw new ArgumentOutOfRangeException(nameof(geometry), geometry, "A card has at least one multiprocessor and 256 threads per multiprocessor.");
            _seed = unchecked((ulong)seed);
            _geometry = geometry;
        }

        /// <summary>The next noise tensor of <paramref name="shape"/> from the stream. The caller disposes it.</summary>
        public Tensor Randn(TensorShape shape)
        {
            Tensor noise = new(shape, DType.F32);
            Span<float> values = noise.AsSpan<float>();
            long numel = values.Length;
            if (numel == 0)
                return noise;

            long blocksPerMultiprocessor = _geometry.MaxThreadsPerMultiProcessor / BlockSize;
            long grid = Math.Min((numel + BlockSize - 1) / BlockSize, _geometry.MultiProcessorCount * blocksPerMultiprocessor);
            long threads = grid * BlockSize;
            long iterations = (numel - 1) / (threads * Unroll) + 1;
            uint key0 = (uint)_seed, key1 = (uint)(_seed >> 32);

            for (long thread = 0; thread < threads; thread++)
            {
                for (long j = 0; j < iterations; j++)
                {
                    ulong counter = _offset + (ulong)j;
                    (uint x, uint y, uint z, uint w) = Philox((uint)counter, (uint)(counter >> 32), (uint)thread, (uint)(thread >> 32), key0, key1);
                    (float a, float b) = BoxMuller(x, y);
                    (float c, float d) = BoxMuller(z, w);
                    long baseIndex = j * threads * Unroll + thread;
                    Store(values, baseIndex, a);
                    Store(values, baseIndex + threads, b);
                    Store(values, baseIndex + 2 * threads, c);
                    Store(values, baseIndex + 3 * threads, d);
                }
            }

            _offset += (ulong)iterations;
            return noise;
        }

        private static void Store(Span<float> values, long index, float value)
        {
            if (index < values.Length)
                values[(int)index] = value;
        }
    }

    /// <summary>Philox4x32-10: ten rounds of two 32 x 32 to 64-bit multiplications, the key advanced by the golden-ratio constants between rounds.</summary>
    private static (uint, uint, uint, uint) Philox(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1)
    {
        for (int round = 0; round < 10; round++)
        {
            ulong p0 = (ulong)M0 * c0, p1 = (ulong)M1 * c2;
            (c0, c1, c2, c3) = ((uint)(p1 >> 32) ^ c1 ^ k0, (uint)p1, (uint)(p0 >> 32) ^ c3 ^ k1, (uint)p0);
            k0 += W0;
            k1 += W1;
        }
        return (c0, c1, c2, c3);
    }

    /// <summary>cuRAND's float <c>_curand_box_muller</c>: a normal pair (sine first) from two 32-bit outputs.</summary>
    private static (float, float) BoxMuller(uint x, uint y)
    {
        float u = x * TwoPow32Inv + TwoPow32InvHalf;
        float v = y * TwoPow32Inv2Pi + TwoPow32Inv2PiHalf;
        float radius = MathF.Sqrt(-2.0f * MathF.Log(u));
        return (MathF.Sin(v) * radius, MathF.Cos(v) * radius);
    }
}
