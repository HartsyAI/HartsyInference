using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The A/B for <c>numerics.tileFromDevice</c> on one attention call at production width (32 heads of 128, 4600 tokens). The free-memory reading
/// is forced to two values. With the knob on and a planned resident size, the gate path must not move with the reading, so the outputs are bit-identical.
/// With the knob off, the gate reads free memory and the path can move (tiled against materialized), which shows up as a rounding-level difference.</summary>
[Trait("Category", "GpuIntegration")]
[Collection("SdpaKnobs")]
public sealed class SdpaTileFromDeviceGpuTests
{
    private const int Heads = 32, HeadDim = 128, Tokens = 4600;
    private const ulong Gib = 1UL << 30;

    /// <summary>One path's relative L2 against the FP64 reference. The F32 attention GEMMs may run in TF32 (10 mantissa bits, as F16): unit roundoff
    /// u = 2^-11. P·V dominates; with near-uniform P and zero-mean V the rounding of P and V adds in quadrature like the output terms, so a relative
    /// error uniform in ±u on both gives sqrt(2/3)·u ≈ 4.0e-4. Measured on the RTX 3060 (2026-12-04): 2.57e-4 for either path in TF32, 2.4e-7 to
    /// 1.2e-6 in FP32.</summary>
    private static readonly double PathBound = Math.Sqrt(2.0 / 3.0) * Math.Pow(2, -11);

    /// <summary>Two paths each within <see cref="PathBound"/> of the reference differ by at most twice it (≈ 8.0e-4). cuBLAS may run either path's
    /// GEMMs in TF32 or FP32 by shape, arch and tile height (the tile height follows real free VRAM), so the gap is not stable across cards:
    /// RTX 3060 1.1e-5 (both TF32), 2.57e-4 with a one-row tile (FP32 against TF32); RTX 4090 1.017e-4, which matches one path's QK in FP32 (1.02e-4
    /// modelled). The old 1e-4 bound sat below that.</summary>
    private static readonly double GapBound = 2 * PathBound;

    /// <summary>Query rows per head checked against the FP64 reference; the stride crosses tile boundaries at any height.</summary>
    private const int SampledRows = 16, RowStride = 287;

    private readonly ITestOutputHelper _output;

    public SdpaTileFromDeviceGpuTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void KnobOn_TheSameHeadroom_GivesTheSamePathAtTwoFreeReadings()
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        // A 1 GiB noted headroom caps the budget at 1 GiB: the 2.7 GiB score matrix is tiled at both readings.
        float[] tight = Run(knobOn: true, freeBytes: 2 * Gib, headroom: 1 * Gib).Output;
        float[] loose = Run(knobOn: true, freeBytes: 20 * Gib, headroom: 1 * Gib).Output;
        double gap = RelativeL2(tight, loose);
        _output.WriteLine($"knob on: relative L2 between free readings 2 GiB and 20 GiB: {gap:E3}");
        Assert.True(tight.AsSpan().SequenceEqual(loose), $"knob on: outputs differ across free readings (relative L2 {gap:E3})");
    }

    [Fact]
    public void KnobOff_TheFreeReadingCanMoveThePath_ByRoundingOnly()
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        (float[] tight, string? tightRoute) = Run(knobOn: false, freeBytes: 2 * Gib, headroom: 0);
        (float[] loose, string? looseRoute) = Run(knobOn: false, freeBytes: 20 * Gib, headroom: 0);
        (double[] exact, double[] tf32) = SampledReferences();
        double tightError = RelativeL2(Sample(tight), exact), looseError = RelativeL2(Sample(loose), exact);
        // Against the all-TF32 model: near 0 when a path is all TF32, about 2.6e-4 when it is all FP32, about 1e-4 when only its QK is FP32.
        _output.WriteLine($"free 2 GiB: route {tightRoute}, relative L2 vs FP64 {tightError:E3}, vs TF32 model {RelativeL2(Sample(tight), tf32):E3}");
        _output.WriteLine($"free 20 GiB: route {looseRoute}, relative L2 vs FP64 {looseError:E3}, vs TF32 model {RelativeL2(Sample(loose), tf32):E3}");
        double gap = RelativeL2(tight, loose);
        _output.WriteLine($"knob off: relative L2 between free readings 2 GiB and 20 GiB: {gap:E3} (bound {GapBound:E3})");
        Assert.True(tightError < PathBound, $"free 2 GiB ({tightRoute}): relative L2 {tightError:E3} vs FP64 is past rounding ({PathBound:E3})");
        Assert.True(looseError < PathBound, $"free 20 GiB ({looseRoute}): relative L2 {looseError:E3} vs FP64 is past rounding ({PathBound:E3})");
        Assert.True(gap < GapBound, $"knob off: the path change is larger than rounding: relative L2 {gap:E3} (bound {GapBound:E3})");
    }

    private static (float[] Output, string? Route) Run(bool knobOn, ulong freeBytes, ulong headroom)
    {
        if (knobOn) KnobStore.Set(EngineKnobs.TileFromDevice, true);
        try
        {
            using CudaBackend backend = new(0, PtxDir());
            backend.TestFreeVramOverride = () => (nuint)freeBytes;
            backend.NoteAttentionHeadroom((long)headroom);
            Random rng = new(5);
            using Tensor q = Random(rng), k = Random(rng), v = Random(rng);
            using Tensor output = new(new TensorShape(1, Heads, Tokens, HeadDim), DType.F32);
            backend.ScaledDotProductAttention(output, q, k, v, null, 1f / MathF.Sqrt(HeadDim));
            string? route = CudaBackend.LastAttentionRoute;
            backend.OffloadActivation(output);
            return (output.AsReadOnlySpan<float>().ToArray(), route);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.TileFromDevice);
        }
    }

    private static Tensor Random(Random rng)
    {
        Tensor t = new(new TensorShape(1, Heads, Tokens, HeadDim), DType.F32);
        Fill(rng, t.AsSpan<float>());
        return t;
    }

    private static void Fill(Random rng, Span<float> values)
    {
        for (int i = 0; i < values.Length; i++)
            values[i] = (float)(rng.NextDouble() - 0.5);
    }

    /// <summary>The sampled rows in FP64, and in FP64 with every GEMM operand rounded to TF32 (round to nearest even) as an all-TF32 path would.</summary>
    private static (double[] Exact, double[] Tf32) SampledReferences()
    {
        int count = Heads * Tokens * HeadDim;
        float[] q = new float[count], k = new float[count], v = new float[count];
        Random rng = new(5);
        Fill(rng, q);
        Fill(rng, k);
        Fill(rng, v);
        return (Reference(q, k, v, tf32: false), Reference(q, k, v, tf32: true));
    }

    private static double[] Reference(float[] q, float[] k, float[] v, bool tf32)
    {
        double scale = 1.0 / Math.Sqrt(HeadDim);
        double[] result = new double[Heads * SampledRows * HeadDim];
        Parallel.For(0, Heads * SampledRows, index =>
        {
            int head = index / SampledRows;
            long headBase = (long)head * Tokens * HeadDim, queryBase = headBase + (long)(index % SampledRows) * RowStride * HeadDim;
            double[] p = new double[Tokens];
            double max = double.NegativeInfinity, sum = 0;
            for (int j = 0; j < Tokens; j++)
            {
                double dot = 0;
                for (int c = 0; c < HeadDim; c++)
                    dot += (double)Round(q[queryBase + c], tf32) * Round(k[headBase + (long)j * HeadDim + c], tf32);
                p[j] = tf32 ? (float)(dot * scale) : dot * scale;
                max = Math.Max(max, p[j]);
            }
            for (int j = 0; j < Tokens; j++) { p[j] = Math.Exp(p[j] - max); sum += p[j]; }
            for (int j = 0; j < Tokens; j++) p[j] = tf32 ? Round((float)(p[j] / sum), true) : p[j] / sum;
            for (int c = 0; c < HeadDim; c++)
            {
                double acc = 0;
                for (int j = 0; j < Tokens; j++)
                    acc += p[j] * Round(v[headBase + (long)j * HeadDim + c], tf32);
                result[(long)index * HeadDim + c] = acc;
            }
        });
        return result;
    }

    private static float Round(float x, bool tf32)
    {
        if (!tf32) return x;
        uint bits = BitConverter.SingleToUInt32Bits(x);
        return BitConverter.UInt32BitsToSingle((bits + 0xFFFu + ((bits >> 13) & 1u)) & ~0x1FFFu);
    }

    private static double[] Sample(float[] output)
    {
        double[] result = new double[Heads * SampledRows * HeadDim];
        for (int head = 0; head < Heads; head++)
            for (int row = 0; row < SampledRows; row++)
                for (int c = 0; c < HeadDim; c++)
                    result[((long)head * SampledRows + row) * HeadDim + c] = output[((long)head * Tokens + (long)row * RowStride) * HeadDim + c];
        return result;
    }

    private static double RelativeL2(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double error = 0, reference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            reference += expected[i] * (double)expected[i];
        }

        return Math.Sqrt(error / reference);
    }

    private static double RelativeL2(ReadOnlySpan<double> actual, ReadOnlySpan<double> expected)
    {
        double error = 0, reference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            reference += expected[i] * expected[i];
        }

        return Math.Sqrt(error / reference);
    }

    private static string PtxDir()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate)) return candidate;
        }

        throw new DirectoryNotFoundException("src/HartsyInference.Cuda/Ptx not found above the test binary.");
    }
}
