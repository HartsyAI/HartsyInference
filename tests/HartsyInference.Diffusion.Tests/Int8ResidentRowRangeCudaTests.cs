using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A resident <c>int8_tensorwise</c> weight (not full-precision, so the IMMA chain serves it) computed over a row range, the shape
/// MiniMax-H3's chunked attention uses for its packed qkv projection (rows [inner, 3·inner) for k and v, then [0, inner) for q). The range runs
/// on the resident chain from offset pointers and never dequantizes on the host: <see cref="CudaBackend.HostDequantCount"/> stays 0 where it
/// counted one per call before. Synthetic weights only.</summary>
/// <remarks><para>Range against whole weight: bit-equal without a LoRA adjunct. The activation is quantized per row whatever N is, the int32
/// accumulation is exact, and the dequant epilogue is the same elementwise <c>d·rowScale·wScale + bias</c> on the same values, so only the
/// pointers differ. Every case keeps the token count under the fused mma kernel's floor, so both calls take the cuBLASLt pair.</para>
/// <para>With an active adjunct the sliced adjunct GEMM has a different N from the whole one, so cuBLAS may accumulate its rank-r products in a
/// different order: <see cref="AdjunctBound"/>.</para>
/// <para>Range against the old host fallback (the same weight dequantized to BF16 on the host, then the dense GEMM over the same rows): bounded
/// by <see cref="DuoInt8DriftTests.BlockBound"/>, the bound <see cref="DuoInt8GpuTests"/> holds the resident int8 GEMM to against the BF16
/// weights. The difference is the activation's per-row int8 rounding, about 1% relative here; a misplaced row would be order one. It must
/// also differ (above 1e-6), or the IMMA chain did not run.</para>
/// <para>ConvRot: the rotation acts along K inside each row, so a row range leaves it alone. The host codec's half of that is
/// <c>Fibo2Int8ConvRotTests.RowSplit_OfPackedFusedWeights_DequantizesToTheFusedRows</c>; the device half is the group-64 cases here.</para></remarks>
[Trait("Category", "GpuIntegration")]
public sealed class Int8ResidentRowRangeCudaTests(ITestOutputHelper output)
{
    private const int Tokens = 64;
    private const int Columns = 256;
    private const int Inner = 128;
    private const int Rows = 3 * Inner;
    private const int Rank = 4;

    /// <summary>Range against whole weight with an active adjunct, relative RMS: F32 rounding of the adjunct's rank-4 GEMM at another N.</summary>
    private const double AdjunctBound = 1e-5;

    /// <summary>A refused range against the dense BF16 window: <c>HostDequantVisibilityCudaTests.DenseBound</c>, the bound that test holds the
    /// host fallback to (the fallback's transient dequant takes a different cast route from the cached dense weight).</summary>
    private const double FallbackBound = 1e-2;

    /// <summary>ConvRot group 0 and 64, with and without a bias, with and without an active adjunct, in F32; and F16 activations into an F16
    /// output (the bias then has to be F16 too), rotated, with a bias. Every lane runs; the failures are reported together.</summary>
    [CudaDeviceFact]
    public void ARowRangeRunsOnTheResidentChain()
    {
        List<(int Group, bool Bias, bool Adjunct, bool F16)> lanes = [];
        foreach (int group in new[] { 0, 64 })
            foreach (bool withBias in new[] { false, true })
                foreach (bool withAdjunct in new[] { false, true })
                    lanes.Add((group, withBias, withAdjunct, false));
        lanes.Add((64, true, false, true));
        List<string> failures = [];
        foreach ((int group, bool withBias, bool withAdjunct, bool f16) in lanes)
        {
            try
            {
                RunLane(group, withBias, withAdjunct, f16);
            }
            catch (Exception error) when (error is Xunit.Sdk.XunitException)
            {
                failures.Add(error.Message);
            }
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private void RunLane(int group, bool withBias, bool withAdjunct, bool f16)
    {
        DType io = f16 ? DType.F16 : DType.F32;
        string lane = $"group {group}, bias {withBias}, adjunct {withAdjunct}, {io.Name}";
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Weights w = new(Rows, Columns, group, seed: 7 + group, withAdjunct);
        using Tensor input = Random(new TensorShape(Tokens, Columns), 11, io);
        using Tensor? bias = withBias ? Random(new TensorShape(Rows), 12, io) : null;

        backend.ResetHostDequantCount();
        float[] whole = Linear(backend, input, w.Packed, bias, io);
        Assert.True(backend.HostDequantCount == 0, $"{lane}: the whole weight left the resident chain");

        // H3's two ranges, k/v first then q, in the order AttentionChunked issues them.
        foreach ((int offset, int count) in new[] { (Inner, 2 * Inner), (0, Inner) })
        {
            backend.ResetHostDequantCount();
            float[] range = Window(backend, input, w.Packed, bias, offset, count, io);
            Assert.True(backend.HostDequantCount == 0,
                $"{lane}, rows [{offset}, {offset + count}): dequantized on the host {backend.HostDequantCount} time(s)");

            float[] slice = Slice(whole, Rows, offset, count);
            if (withAdjunct)
            {
                double rel = LongCatTestData.RelRms(range, slice);
                output.WriteLine(FormattableString.Invariant($"{lane}, rows [{offset}, {offset + count}): range against whole {rel:E3}"));
                Assert.True(rel <= AdjunctBound, $"{lane}: the range differs from the whole weight's rows by {rel:E3}");
            }
            else
            {
                AssertSameBits(slice, range, $"{lane}, rows [{offset}, {offset + count}): range against whole");
            }

            float[] fallback = Window(backend, input, w.Dense, bias, offset, count, io);
            double gap = LongCatTestData.RelRms(range, fallback);
            output.WriteLine(FormattableString.Invariant(
                $"{lane}, rows [{offset}, {offset + count}): against the host-dequant BF16 GEMM {gap:E3} (bound {DuoInt8DriftTests.BlockBound:E0})"));
            Assert.InRange(gap, 1e-6, DuoInt8DriftTests.BlockBound);
        }
        backend.FreeWeights(w.All);
    }

    /// <summary>The alignment the IMMA chain keeps for a range: a count that is a multiple of 4, and a first row on a 256-byte boundary (the
    /// cuBLASLt heuristic's default for the weight operand, which <c>Int8GemmExecutor</c> does not lower). With k = 192 an offset of 4 rows is
    /// 768 bytes and runs on the chain; an offset of 2 rows (384 bytes) and a count of 126 are refused, counted, and computed by the host
    /// fallback, never from a misaligned operand.</summary>
    [CudaDeviceFact]
    public void AnUnalignedRangeFallsBackAndAnAlignedOneDoesNot()
    {
        const int Width = 192, Height = 136;
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Weights w = new(Height, Width, group: 64, seed: 5, withAdjunct: false);
        using Tensor input = Random(new TensorShape(Tokens, Width), 13, DType.F32);
        using Tensor bias = Random(new TensorShape(Height), 14, DType.F32);
        float[] whole = Linear(backend, input, w.Packed, bias, DType.F32);

        backend.ResetHostDequantCount();
        float[] aligned = Window(backend, input, w.Packed, bias, 4, 128, DType.F32);
        Assert.Equal(0, backend.HostDequantCount);
        AssertSameBits(Slice(whole, Height, 4, 128), aligned, "rows [4, 132) at k = 192 (768 bytes)");

        foreach ((int offset, int count, string why) in new[] { (2, 128, "offset 384 bytes"), (4, 126, "count 126") })
        {
            backend.ResetHostDequantCount();
            float[] refused = Window(backend, input, w.Packed, bias, offset, count, DType.F32);
            Assert.True(backend.HostDequantCount == 1, $"{why}: expected one host dequant, counted {backend.HostDequantCount}");
            float[] dense = Window(backend, input, w.Dense, bias, offset, count, DType.F32);
            double rel = LongCatTestData.RelRms(refused, dense);
            output.WriteLine(FormattableString.Invariant($"{why}: the host fallback against the dense BF16 window {rel:E3}"));
            Assert.True(rel <= FallbackBound, $"{why}: the fallback differs from the dense BF16 window by {rel:E3}");
        }
        backend.FreeWeights(w.All);
    }

    /// <summary>H3's real fused qkv shape: <c>[3·7168, 5376]</c> (inner = 56 x 128, hidden = 5376), ConvRot group 64, F32 in and out with an F32
    /// bias, over AttentionChunked's two ranges (7168, 14336) and (0, 7168). The k/v range's weight pointer sits 7168 x 5376 = 38,535,168 bytes
    /// (150,528 x 256) into the buffer, and the cuBLASLt heuristic picks its algorithm for N = 14336, K = 5376. The weight is 115 MB of random
    /// levels with per-row scales that spread over 11x and differ between neighbours, so a slice off by one row, a wrong lda or a mis-offset scale
    /// or bias moves the result by order one. Device memory stays near 200 MB (weight, a 256-token activation, the whole 22 MB output and the
    /// int32 accumulator). Range against whole: bit-equal. Range against the exact host product on sampled rows: <see cref="DuoInt8DriftTests.BlockBound"/>
    /// (the activation's int8 rounding, about 1% here).</summary>
    [CudaDeviceFact]
    public void H3sFusedQkvShapeRunsBothRangesOnTheResidentChain()
    {
        const int Hidden = 5376, H3Inner = 56 * 128, QkvRows = 3 * H3Inner, H3Tokens = 256, Group = 64;
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor weight = SpreadInt8Weight(QkvRows, Hidden, Group, seed: 61, out Tensor scale);
        using Tensor rowScale = scale;
        using Tensor input = Random(new TensorShape(H3Tokens, Hidden), 62, DType.F32);
        using Tensor bias = Random(new TensorShape(QkvRows), 63, DType.F32);

        backend.ResetHostDequantCount();
        float[] whole = Linear(backend, input, weight, bias, DType.F32);
        Assert.Equal(0, backend.HostDequantCount);
        List<string> failures = [];
        foreach ((int offset, int count) in new[] { (H3Inner, 2 * H3Inner), (0, H3Inner) })
        {
            backend.ResetHostDequantCount();
            float[] range = Window(backend, input, weight, bias, offset, count, DType.F32);
            string what = $"[{QkvRows}, {Hidden}] rows [{offset}, {offset + count})";
            if (backend.HostDequantCount != 0) failures.Add($"{what}: dequantized on the host {backend.HostDequantCount} time(s)");
            AssertSameBits(Slice(whole, QkvRows, offset, count), range, $"{what}: range against whole");
            double rel = AgainstExactRows(range, input, weight, bias, Group, offset, count, out int sampled);
            output.WriteLine(FormattableString.Invariant(
                $"{what}: against the exact host product over {sampled} sampled rows {rel:E3} (bound {DuoInt8DriftTests.BlockBound:E0})"));
            if (rel > DuoInt8DriftTests.BlockBound) failures.Add($"{what}: differs from the exact host product by {rel:E3}");
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
        backend.FreeWeights([weight, bias]);
    }

    /// <summary>The fused int8 mma GEMM+dequant kernel on a range: an F16 output at the kernel's 1024-row floor, with N and K whole tiles and
    /// k ≤ 2n ≤ 4k for both the whole <c>[1024, 512]</c> weight and the range (512, 512), so both calls take it
    /// (<see cref="CudaBackend.FusedInt8MmaCount"/> counts one launch each) and the range reads the offset weight through the kernel's 16-byte
    /// <c>cp.async</c> and the offset row scale and bias (cast whole to F32) through its epilogue. Range against whole: bit-equal (exact int32 accumulation, the same per-element epilogue). Against
    /// the exact host product on sampled rows: <see cref="DuoInt8DriftTests.BlockBound"/>.</summary>
    [CudaDeviceFact]
    public void AnF16RangeAtTheFusedKernelFloorTakesTheFusedKernel()
    {
        const int Width = 512, Height = 1024, LongTokens = 1024, Group = 64, Offset = 512, Count = 512;
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor weight = SpreadInt8Weight(Height, Width, Group, seed: 71, out Tensor scale);
        using Tensor rowScale = scale;
        using Tensor input = Random(new TensorShape(LongTokens, Width), 72, DType.F16);
        using Tensor bias = Random(new TensorShape(Height), 73, DType.F16);

        backend.ResetHostDequantCount();
        backend.ResetFusedInt8MmaCount();
        float[] whole = Linear(backend, input, weight, bias, DType.F16);
        Assert.True(backend.FusedInt8MmaCount == 1,
            $"the whole [{Height}, {Width}] call launched the fused mma kernel {backend.FusedInt8MmaCount} time(s), expected 1 (is int8_mma_gemm.ptx loaded?)");

        backend.ResetFusedInt8MmaCount();
        float[] range = Window(backend, input, weight, bias, Offset, Count, DType.F16);
        Assert.True(backend.FusedInt8MmaCount == 1,
            $"the range ({Offset}, {Count}) launched the fused mma kernel {backend.FusedInt8MmaCount} time(s), expected 1");
        Assert.Equal(0, backend.HostDequantCount);
        AssertSameBits(Slice(whole, Height, Offset, Count), range, $"F16 range ({Offset}, {Count}) on the fused kernel against whole");
        double rel = AgainstExactRows(range, input, weight, bias, Group, Offset, Count, out int sampled);
        output.WriteLine(FormattableString.Invariant(
            $"F16 range on the fused kernel: against the exact host product over {sampled} sampled rows {rel:E3} (bound {DuoInt8DriftTests.BlockBound:E0})"));
        Assert.True(rel <= DuoInt8DriftTests.BlockBound, $"the fused-kernel range differs from the exact host product by {rel:E3}");
        backend.FreeWeights([weight, bias]);
    }

    /// <summary>A rotated int8 weight of random levels whose per-row scales spread over 11x and differ between neighbours (a row-shifted scale
    /// moves its row's output by order one).</summary>
    private static Tensor SpreadInt8Weight(int rows, int columns, int group, int seed, out Tensor scale)
    {
        Tensor weight = new(new TensorShape(rows, columns), DType.I8);
        Span<byte> levels = weight.AsSpan<byte>();
        new Random(seed).NextBytes(levels);
        for (int i = 0; i < levels.Length; i++)
            if (levels[i] == 0x80) levels[i] = 0x81; // -128 is outside the symmetric int8 range the quantizer writes
        scale = new Tensor(new TensorShape(rows), DType.F32);
        Span<float> scales = scale.AsSpan<float>();
        for (int r = 0; r < rows; r++)
            scales[r] = 2e-4f * (1f + ((r * 7919) % 1009) / 100f);
        weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = group };
        return weight;
    }

    /// <summary>Relative RMS of a range output against the exact product on sampled rows, computed on the host in double: the stored weight is
    /// <c>levels·scale</c> in the rotated basis, so <c>x·Wᵀ = (x·H)·(levels·scale)ᵀ + bias</c> with H the ConvRot group rotation. The sample is
    /// the first three rows, the last two and every 64th row of the range.</summary>
    private static double AgainstExactRows(float[] range, Tensor input, Tensor weight, Tensor bias, int group, int offset, int count, out int sampled)
    {
        int tokens = (int)input.Shape[0], k = (int)input.Shape[1];
        float[] x = Values(input);
        for (int t = 0; t < tokens; t++)
            Int8ConvRotCodec.ApplyRotationInPlace(x.AsSpan(t * k, k), group);
        ReadOnlySpan<sbyte> levels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(weight.AsReadOnlySpan<byte>());
        ReadOnlySpan<float> scales = weight.QuantInfo!.RowScale!.AsReadOnlySpan<float>();
        float[] b = Values(bias);
        SortedSet<int> rows = [0, 1, 2, count - 2, count - 1];
        for (int j = 0; j < count; j += 64) rows.Add(j);
        sampled = rows.Count;
        List<float> got = [], want = [];
        foreach (int j in rows)
        {
            int r = offset + j;
            ReadOnlySpan<sbyte> row = levels.Slice(r * k, k);
            for (int t = 0; t < tokens; t++)
            {
                double sum = 0;
                for (int c = 0; c < k; c++) sum += (double)x[t * k + c] * row[c];
                want.Add((float)(sum * scales[r] + b[r]));
                got.Add(range[t * count + j]);
            }
        }
        return LongCatTestData.RelRms(got.ToArray(), want.ToArray());
    }

    /// <summary>The packed int8 weight (optionally a view carrying a rank-4 LoRA adjunct) and its host dequant to BF16, the operand the old
    /// fallback built, carrying the same adjunct so the fallback reference applies it the same way.</summary>
    private sealed class Weights : IDisposable
    {
        private readonly Tensor _base, _scale, _denseBase;
        private readonly Tensor? _down, _up;

        public Weights(int rows, int columns, int group, int seed, bool withAdjunct)
        {
            using (Tensor values = LongCatTestData.Random(new TensorShape(rows, columns), seed, 0.05f))
                (_base, _scale) = Int8ConvRotCodec.QuantizeFromF32(values, group);
            _base.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = _scale, ConvRotGroupSize = group };
            _denseBase = Int8ConvRotCodec.DequantToBf16(_base, _scale, group);
            if (!withAdjunct)
            {
                Packed = _base;
                Dense = _denseBase;
                return;
            }
            _down = LongCatTestData.Random(new TensorShape(Rank, columns), seed + 100, 0.05f);
            _up = LongCatTestData.Random(new TensorShape(rows, Rank), seed + 101, 0.05f);
            LowRankAdjunct adjunct = new() { Terms = [new LowRankAdjunctTerm { Down = _down, Up = _up, Scale = 0.5f }] };
            Packed = _base.WithLowRankAdjunct(adjunct);
            Dense = _denseBase.WithLowRankAdjunct(adjunct);
        }

        public Tensor Packed { get; }

        public Tensor Dense { get; }

        public Tensor[] All => _down is null ? [Packed, Dense] : [Packed, Dense, _base, _denseBase, _down, _up!];

        public void Dispose()
        {
            if (!ReferenceEquals(Packed, _base)) Packed.Dispose();
            if (!ReferenceEquals(Dense, _denseBase)) Dense.Dispose();
            _down?.Dispose();
            _up?.Dispose();
            _denseBase.Dispose();
            _base.Dispose();
            _scale.Dispose();
        }
    }

    private static float[] Linear(CudaBackend backend, Tensor input, Tensor weight, Tensor? bias, DType outputType)
    {
        using Tensor result = new(new TensorShape(input.Shape[0], weight.Shape[0]), outputType);
        backend.Linear(result, input, weight, bias);
        return Values(result);
    }

    private static float[] Window(CudaBackend backend, Tensor input, Tensor weight, Tensor? bias, int offset, int count, DType outputType)
    {
        using Tensor result = new(new TensorShape(input.Shape[0], count), outputType);
        backend.LinearWeightRows(result, input, weight, bias, offset, count);
        return Values(result);
    }

    /// <summary>Columns [offset, offset + count) of every token's row of a [tokens, width] output.</summary>
    private static float[] Slice(float[] whole, int width, int offset, int count)
    {
        int tokens = whole.Length / width;
        float[] slice = new float[tokens * count];
        for (int t = 0; t < tokens; t++)
            Array.Copy(whole, t * width + offset, slice, t * count, count);
        return slice;
    }

    private static void AssertSameBits(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(expected[i]) == BitConverter.SingleToUInt32Bits(actual[i]),
                $"{what} differs at element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static float[] Values(Tensor tensor)
    {
        if (tensor.DType == DType.F32)
            return tensor.AsReadOnlySpan<float>().ToArray();
        using Tensor wide = tensor.CastTo(DType.F32);
        return wide.AsReadOnlySpan<float>().ToArray();
    }

    private static Tensor Random(TensorShape shape, int seed, DType dtype)
    {
        Tensor wide = LongCatTestData.Random(shape, seed);
        if (dtype == DType.F32)
            return wide;
        using (wide)
            return wide.CastTo(dtype);
    }
}
