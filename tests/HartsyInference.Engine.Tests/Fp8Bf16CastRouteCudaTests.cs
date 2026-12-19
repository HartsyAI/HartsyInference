using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>The fp8 to BF16 weight cast on a card without native fp8 tensor cores (SM 8.0 to 8.7, the RTX 3060's class) goes fp8 to F16
/// into the destination and then F16 to BF16 in place, with no staging buffers, and gives the same bits as the old F16 and F32 ladder.
/// Both routes run on one card through <see cref="CudaBackend.ForceFp8Bf16CastLadderForTest"/>. A native-fp8 card (SM 8.9+) keeps the
/// ladder. Synthetic codes and tiny weights, no downloads.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Fp8Bf16CastRouteCudaTests(ITestOutputHelper output)
{
    private const int M = 32, N = 64, K = 128;

    [CudaDeviceFact]
    public void EveryE4m3CodeCastsToTheSameBf16BitsOnBothRoutes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        bool expectInPlace = ExpectsInPlace(cuda);
        // All 256 codes, then the same codes with five more so the in-place kernel's tail (count not a multiple of 8) runs too.
        byte[] all = Enumerable.Range(0, 256).Select(code => (byte)code).ToArray();
        byte[] tail = [.. all, 0x01, 0x38, 0x7E, 0x80, 0xFE];
        foreach (byte[] codes in new[] { all, tail })
        {
            ushort[] fast = Cast(cuda, codes, forceLadder: false, offset: 0, expectInPlace);
            ushort[] ladder = Cast(cuda, codes, forceLadder: true, offset: 0, expectInPlace: false);
            AssertSameBits(ladder, fast, $"{codes.Length} codes");
            // One BF16 element in, the destination is 2-byte but not 16-byte aligned: the in-place kernel's vector loads refuse it.
            ushort[] unaligned = Cast(cuda, codes, forceLadder: false, offset: 1, expectInPlace: false);
            AssertSameBits(ladder, unaligned, $"{codes.Length} codes, unaligned destination");
        }
    }

    [CudaDeviceFact]
    public void TheFp8LinearTakesTheInPlaceCastWithoutAHostRoundTripAndMatchesTheLadderBitForBit() => LinearOnBothRoutes(scale: 1f);

    /// <summary>The fp8_scaled case every real checkpoint uses (Flux, Z-Image, H3): the per-tensor scale rides the GEMM's alpha on both
    /// routes, so the outputs stay bit-equal. A change that moved the scale into one route's cast would break this.</summary>
    [CudaDeviceFact]
    public void TheScaledFp8LinearMatchesTheLadderBitForBit() => LinearOnBothRoutes(scale: 0.0371f);

    private void LinearOnBothRoutes(float scale)
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        bool expectInPlace = ExpectsInPlace(cuda);
        // The cast route is what is under test, so the native fp8 GEMM is off (it is off by default below SM 8.9) and every call casts
        // its weight transiently instead of reading a cached cast.
        cuda.EnableNativeFp8Gemm = false;
        cuda.CacheWeightCasts = false;

        Random rng = new(86);
        using Tensor weight = new(new TensorShape(N, K), DType.F8E4M3);
        Span<byte> codes = weight.AsSpan<byte>();
        for (int i = 0; i < codes.Length; i++)
        {
            byte code = (byte)rng.Next(256);
            codes[i] = (code & 0x7F) == 0x7F ? (byte)0x38 : code;   // finite codes: 0x7F and 0xFF are NaN
        }
        weight.Fp8ScaleFactor = scale;
        using Tensor input = Random(rng, M, K);
        using Tensor bias = Random(rng, N);
        try
        {
            float[] fast = Linear(cuda, input, weight, bias, forceLadder: false, expectInPlace);
            float[] ladder = Linear(cuda, input, weight, bias, forceLadder: true, expectInPlace: false);
            if (scale != 1f)
            {
                // The scale must reach the output: the same weight unscaled gives a different product.
                weight.Fp8ScaleFactor = 1f;
                float[] unscaled = Linear(cuda, input, weight, bias, forceLadder: false, expectInPlace);
                Assert.False(unscaled.AsSpan().SequenceEqual(fast), "the fp8 scale did not change the output");
            }
            Assert.Equal(ladder.Length, fast.Length);
            for (int i = 0; i < ladder.Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(ladder[i]) == BitConverter.SingleToInt32Bits(fast[i]),
                    $"output {i}: ladder {ladder[i]:R}, in-place route {fast[i]:R}");
        }
        finally
        {
            cuda.FreeWeights([weight, bias]);
            cuda.FreeActivations();
        }
    }

    /// <summary>Slack for the device-wide memory reading: the stream-ordered pool grows in 2 MB granules.</summary>
    private const long MemorySlackBytes = 4L << 20;

    /// <summary>Casting a set of fp8 weights through the Linear (transient casts, the H3 fp8 recipe's setting) leaves no more device memory in
    /// use on the in-place route than on the ladder: neither with the freed blocks still parked in the pool, nor after the pool is trimmed.
    /// Each arm is a delta from its own baseline, taken with the activations freed and the pool trimmed, and the weights are made resident
    /// before either baseline, so the second arm cannot ride on the first arm's uploads or pool blocks.</summary>
    [CudaDeviceFact]
    public void CastingASetOfFp8WeightsHoldsNoMoreDeviceMemoryOnTheInPlaceRoute()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        bool expectInPlace = ExpectsInPlace(cuda);
        cuda.EnableNativeFp8Gemm = false;
        cuda.CacheWeightCasts = false;
        Random rng = new(87);
        // Varied sizes, the largest 8 Mi elements: 48 MB of ladder staging on its own.
        (int Rows, int Columns)[] shapes = [(2048, 4096), (1024, 2048), (4096, 1024), (512, 3072)];
        Tensor[] weights = shapes.Select(shape => Fp8Weight(rng, shape.Rows, shape.Columns)).ToArray();
        Tensor[] inputs = shapes.Select(shape => Random(rng, M, shape.Columns)).ToArray();
        try
        {
            cuda.PreloadWeights(weights);
            (long ladderParked, long ladderKept) = CastAll(cuda, weights, inputs, forceLadder: true, expectInPlace: false);
            (long fastParked, long fastKept) = CastAll(cuda, weights, inputs, forceLadder: false, expectInPlace);
            output.WriteLine($"device bytes in use over the baseline: ladder {ladderParked >> 20} MB parked in the pool, {ladderKept >> 20} MB "
                + $"after the trim; in-place route {fastParked >> 20} MB parked, {fastKept >> 20} MB after the trim");
            Assert.True(fastParked <= ladderParked + MemorySlackBytes,
                $"the in-place route parks {fastParked >> 20} MB in the pool, the ladder {ladderParked >> 20} MB");
            Assert.True(fastKept <= ladderKept + MemorySlackBytes,
                $"after the trim the in-place route holds {fastKept >> 20} MB, the ladder {ladderKept >> 20} MB");
        }
        finally
        {
            cuda.FreeWeights(weights);
            cuda.FreeActivations();
            foreach (Tensor tensor in weights.Concat(inputs)) tensor.Dispose();
        }
    }

    /// <summary>The residency cache's "weights" bytes (the figure the preload trace prints) after the same set of fp8 weights is cast by each
    /// route, with the weights NOT preloaded, as on H3's streamed DiT: each Linear runs twice, so a weight that misses twice is auto-promoted.
    /// On a card with room both routes must end with exactly the same resident bytes, each weight resident once at its fp8 size and no cast
    /// cached. The real-run offset came from promotions the ladder's parked pool blocks refused under a tight card, which this test cannot
    /// make; it pins that the in-place route itself adds no resident bytes.</summary>
    [CudaDeviceFact]
    public void StreamedFp8WeightsEndWithTheSameResidentBytesOnBothRoutes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        bool expectInPlace = ExpectsInPlace(cuda);
        cuda.EnableNativeFp8Gemm = false;
        cuda.CacheWeightCasts = false;
        Random rng = new(88);
        (int Rows, int Columns)[] shapes = [(2048, 4096), (1024, 2048), (4096, 1024), (512, 3072)];
        long fp8Bytes = shapes.Sum(shape => (long)shape.Rows * shape.Columns);
        long ResidentAfter(bool forceLadder)
        {
            Tensor[] weights = shapes.Select(shape => Fp8Weight(rng, shape.Rows, shape.Columns)).ToArray();
            Tensor[] inputs = shapes.Select(shape => Random(rng, M, shape.Columns)).ToArray();
            try
            {
                cuda.FreeActivations();
                long before = cuda.GetDeviceMemoryUsage().WeightBytes;
                long inPlace = cuda.Fp8Bf16InPlaceCastCount, ladder = cuda.Fp8Bf16LadderCastCount;
                cuda.ForceFp8Bf16CastLadderForTest = forceLadder;
                try
                {
                    for (int pass = 0; pass < 2; pass++)
                        for (int i = 0; i < weights.Length; i++)
                        {
                            using Tensor result = new(new TensorShape(M, weights[i].Shape[0]), DType.F32);
                            cuda.Linear(result, inputs[i], weights[i], null);
                        }
                }
                finally
                {
                    cuda.ForceFp8Bf16CastLadderForTest = false;
                }
                cuda.Sync();
                long resident = cuda.GetDeviceMemoryUsage().WeightBytes - before;
                long casts = 2L * weights.Length;
                Assert.Equal(expectInPlace && !forceLadder ? casts : 0, cuda.Fp8Bf16InPlaceCastCount - inPlace);
                Assert.Equal(expectInPlace && !forceLadder ? 0 : casts, cuda.Fp8Bf16LadderCastCount - ladder);
                return resident;
            }
            finally
            {
                cuda.FreeWeights(weights);
                cuda.FreeActivations();
                cuda.Sync();
                cuda.TrimMemoryPool();
                foreach (Tensor tensor in weights.Concat(inputs)) tensor.Dispose();
            }
        }

        long ladderResident = ResidentAfter(forceLadder: true);
        long fastResident = ResidentAfter(forceLadder: false);
        output.WriteLine($"resident weight bytes after the casts: ladder {ladderResident}, in-place route {fastResident}, the fp8 weights {fp8Bytes}");
        // Both zero would pass the equality with nothing promoted: the test then shows nothing.
        Assert.True(ladderResident > 0 && fastResident > 0,
            $"no weight was auto-promoted (ladder {ladderResident} B, in-place {fastResident} B); is vram.noAutopromote set or the card too full?");
        Assert.Equal(ladderResident, fastResident);
        Assert.True(fastResident <= fp8Bytes, $"{fastResident} resident bytes is more than the {fp8Bytes} B of fp8 weights: a cast was kept");
    }

    /// <summary>Runs one Linear per weight on one route and returns device bytes in use over the arm's own baseline, before and after the pool
    /// trim.</summary>
    private static (long Parked, long Kept) CastAll(CudaBackend cuda, Tensor[] weights, Tensor[] inputs, bool forceLadder, bool expectInPlace)
    {
        cuda.FreeActivations();
        cuda.Sync();
        cuda.TrimMemoryPool();
        long baseline = InUse();
        long inPlace = cuda.Fp8Bf16InPlaceCastCount, ladder = cuda.Fp8Bf16LadderCastCount;
        cuda.ForceFp8Bf16CastLadderForTest = forceLadder;
        try
        {
            for (int i = 0; i < weights.Length; i++)
            {
                using Tensor result = new(new TensorShape(M, weights[i].Shape[0]), DType.F32);
                cuda.Linear(result, inputs[i], weights[i], null);
            }
        }
        finally
        {
            cuda.ForceFp8Bf16CastLadderForTest = false;
        }
        cuda.FreeActivations();
        cuda.Sync();
        long parked = InUse() - baseline;
        cuda.TrimMemoryPool();
        long kept = InUse() - baseline;
        long casts = weights.Length;
        Assert.Equal(expectInPlace ? casts : 0, cuda.Fp8Bf16InPlaceCastCount - inPlace);
        Assert.Equal(expectInPlace ? 0 : casts, cuda.Fp8Bf16LadderCastCount - ladder);
        return (parked, kept);
    }

    private static long InUse()
    {
        (long free, long total) = CudaMemory.GetMemInfo();
        return total - free;
    }

    private static Tensor Fp8Weight(Random rng, int rows, int columns)
    {
        Tensor weight = new(new TensorShape(rows, columns), DType.F8E4M3);
        Span<byte> codes = weight.AsSpan<byte>();
        for (int i = 0; i < codes.Length; i++)
        {
            byte code = (byte)rng.Next(256);
            codes[i] = (code & 0x7F) == 0x7F ? (byte)0x38 : code;
        }
        return weight;
    }

    /// <summary>Whether this card should take the in-place route: SM 8.0 to 8.7. Below 8.0 the optional kernel is not built; from 8.9 the
    /// native fp8 GEMM exists and the cast keeps the ladder.</summary>
    private bool ExpectsInPlace(CudaBackend cuda)
    {
        int sm = cuda.Context.Sm;
        bool expect = sm >= CudaArch.Ampere && !CudaArch.HasFp8TensorCores(sm);
        output.WriteLine($"SM {sm}: expecting the {(expect ? "in-place" : "ladder")} route");
        return expect;
    }

    private static ushort[] Cast(CudaBackend cuda, byte[] codes, bool forceLadder, int offset, bool expectInPlace)
    {
        long inPlace = cuda.Fp8Bf16InPlaceCastCount, ladder = cuda.Fp8Bf16LadderCastCount;
        cuda.ForceFp8Bf16CastLadderForTest = forceLadder;
        try
        {
            ushort[] bits = cuda.CastFp8ToBf16BitsForTest(codes, DType.F8E4M3, offset);
            AssertRoute(cuda, inPlace, ladder, expectInPlace, $"{codes.Length} codes, forceLadder={forceLadder}, offset={offset}");
            return bits;
        }
        finally
        {
            cuda.ForceFp8Bf16CastLadderForTest = false;
        }
    }

    private float[] Linear(CudaBackend cuda, Tensor input, Tensor weight, Tensor bias, bool forceLadder, bool expectInPlace)
    {
        long inPlace = cuda.Fp8Bf16InPlaceCastCount, ladder = cuda.Fp8Bf16LadderCastCount;
        long hostDequant = cuda.HostDequantCount;
        cuda.ForceFp8Bf16CastLadderForTest = forceLadder;
        try
        {
            using Tensor result = new(new TensorShape(M, N), DType.F32);
            cuda.ResetD2hSyncCount();
            cuda.Linear(result, input, weight, bias);
            // Read before the output is: the readback itself is the one sync this test expects.
            long syncs = cuda.GetD2hSyncCount();
            string arm = forceLadder ? "ladder" : "in-place";
            output.WriteLine($"{arm} arm: {syncs} device-to-host syncs, host dequant {cuda.HostDequantCount - hostDequant}");
            Assert.Equal(0, syncs);
            Assert.Equal(hostDequant, cuda.HostDequantCount);
            AssertRoute(cuda, inPlace, ladder, expectInPlace, $"the Linear, {arm} arm");
            return result.AsReadOnlySpan<float>().ToArray();
        }
        finally
        {
            cuda.ForceFp8Bf16CastLadderForTest = false;
        }
    }

    /// <summary>Exactly one fp8 to BF16 cast ran since the counts were taken, on the expected route.</summary>
    private static void AssertRoute(CudaBackend cuda, long inPlaceBefore, long ladderBefore, bool expectInPlace, string what)
    {
        long inPlace = cuda.Fp8Bf16InPlaceCastCount - inPlaceBefore, ladder = cuda.Fp8Bf16LadderCastCount - ladderBefore;
        Assert.True(expectInPlace ? inPlace == 1 && ladder == 0 : inPlace == 0 && ladder == 1,
            $"{what}: {inPlace} in-place and {ladder} ladder casts, expected one {(expectInPlace ? "in-place" : "ladder")} cast"
            + (expectInPlace ? " (is moe_prefill.ptx in the Ptx folder?)" : ""));
    }

    private static void AssertSameBits(ushort[] expected, ushort[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        // Codes 0x7F and 0xFF are NaN; the two routes may round a NaN to different BF16 payloads, so a NaN only has to stay a NaN.
        static bool IsNaN(ushort bits) => (bits & 0x7F80) == 0x7F80 && (bits & 0x007F) != 0;
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i] || (IsNaN(expected[i]) && IsNaN(actual[i])),
                $"{what}: element {i} is 0x{actual[i]:X4}, the ladder gives 0x{expected[i]:X4}");
    }

    private static Tensor Random(Random rng, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return tensor;
    }
}
