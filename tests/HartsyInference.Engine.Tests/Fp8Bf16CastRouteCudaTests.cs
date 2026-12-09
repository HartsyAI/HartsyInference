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
            codes[i] = (code & 0x7F) == 0x7F ? (byte)0x38 : code;   // finite codes; the decoders disagree on 0x7F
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
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i], $"{what}: element {i} is 0x{actual[i]:X4}, the ladder gives 0x{expected[i]:X4}");
    }

    private static Tensor Random(Random rng, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return tensor;
    }
}
