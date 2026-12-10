using System.Collections.Concurrent;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The int8 host-dequant fallback in <c>CudaBackend.LinearCore</c> is visible: each forced reason (a misaligned row range, a BF16 activation, a
/// rotated full-precision layer) counts every fallback call on <see cref="CudaBackend.HostDequantCount"/> and warns once per weight, naming
/// the weight's shape, its format and the reason. The result is deterministic and within BF16 rounding of the dense BF16 linear.</summary>
/// <remarks>The BF16 case reaches its reason only where the W8A8 kernels and the cuBLASLt int8 GEMM are present on the card;
/// without them the gate refuses earlier, with "the W8A8 kernels or the cuBLASLt int8 GEMM are unavailable".</remarks>
[Trait("Category", "GpuIntegration")]
[Collection(DiffusionLogSinkCollection.Name)]
public sealed class HostDequantVisibilityCudaTests : IDisposable
{
    private const int Columns = 256;

    /// <summary>The fallback against the dense BF16 weight through the public entry, relative RMS. The two take different cast routes (the
    /// fallback's transient dequant is never cached), so their GEMMs may differ at BF16 rounding level; a misplaced row would be order one.</summary>
    private const double DenseBound = 1e-2;

    private readonly ConcurrentQueue<string> _warnings = new();
    private readonly ITestOutputHelper output;

    public HostDequantVisibilityCudaTests(ITestOutputHelper output)
    {
        this.output = output;
        // Tests in other classes may log through the same sink in parallel, so only this class's weight shapes are asserted.
        Logs.SetLogger((level, message) => { if (level == LogLevel.Warning) _warnings.Enqueue(message); });
    }

    public void Dispose() => Logs.SetLogger((_, message) => Console.Error.WriteLine(message));

    /// <summary>A row range the IMMA chain serves from offset pointers is no longer a fallback (see <c>Int8ResidentRowRangeCudaTests</c>); one
    /// whose count is not a multiple of 4 still is: offset 2 (512 bytes, aligned) with 130 and 134 rows.</summary>
    [CudaDeviceFact]
    public void ARowRangeCountsEveryCallAndWarnsOncePerWeight() =>
        AssertVisible(rows: 132, otherRows: 136, "is not aligned for the IMMA chain: the count must be a multiple of 4", fullPrecision: false,
            group: 0, DType.F32,
            (backend, output, input, weight, bias) => backend.LinearWeightRows(output, input, weight, bias, 2, (int)output.Shape[1]),
            rowOffset: 2);

    [CudaDeviceFact]
    public void ABf16ActivationCountsEveryCallAndWarnsOncePerWeight() =>
        AssertVisible(rows: 140, otherRows: 144, "the activation is BF16", fullPrecision: false, group: 0, DType.BF16,
            (backend, output, input, weight, bias) => backend.Linear(output, input, weight, bias), rowOffset: 0);

    [CudaDeviceFact]
    public void ARotatedFullPrecisionLayerCountsEveryCallAndWarnsOncePerWeight() =>
        AssertVisible(rows: 148, otherRows: 152, "it is rotated (ConvRot group 256)", fullPrecision: true, group: 256, DType.F32,
            (backend, output, input, weight, bias) => backend.Linear(output, input, weight, bias), rowOffset: 0);

    private delegate void LinearCall(CudaBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias);

    /// <summary>Two calls on one weight count two and warn once; a second weight warns again. Each case has its own row counts, so its
    /// warnings are told apart by shape.</summary>
    private void AssertVisible(int rows, int otherRows, string reason, bool fullPrecision, int group, DType activations, LinearCall call,
        int rowOffset)
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor input = Random(new TensorShape(16, Columns), 41, activations);
        long before = backend.HostDequantCount;
        foreach ((int weightRows, int seed) in new[] { (rows, 42), (otherRows, 43) })
        {
            using Tensor weight = Int8Weight(weightRows, seed, fullPrecision, group, out Tensor scale);
            using Tensor rowScale = scale;
            using Tensor dense = Int8ConvRotCodec.DequantToBf16(weight, scale, group);
            int outRows = weightRows - rowOffset;
            // The whole weight's bias: a row range indexes it from the same offset as the weight (H3 passes qkv_proj.bias whole).
            using Tensor bias = Random(new TensorShape(weightRows), 44, activations);
            using Tensor expected = new(new TensorShape(16, outRows), activations);
            call(backend, expected, input, dense, bias);
            float[] cpu;
            using (HartsyInference.Core.Backends.Cpu.CpuBackend reference = new())
            using (Tensor wide = dense.CastTo(DType.F32))
            using (Tensor inWide = input.CastTo(DType.F32))
            using (Tensor biasWide = bias.CastTo(DType.F32))
            using (Tensor cpuOut = new(new TensorShape(16, outRows), DType.F32))
            {
                ((HartsyInference.Core.Backends.IBackend)reference).LinearWeightRows(cpuOut, inWide, wide, biasWide, rowOffset, outRows);
                cpu = cpuOut.AsReadOnlySpan<float>().ToArray();
            }
            output.WriteLine(FormattableString.Invariant($"{reason}, {weight.Shape}: dense CUDA against CPU {LongCatTestData.RelRms(Values(expected), cpu):E3}"));
            float[]? first = null;
            for (int i = 0; i < 2; i++)
            {
                using Tensor actual = new(new TensorShape(16, outRows), activations);
                call(backend, actual, input, weight, bias);
                float[] values = Values(actual);
                double rel = LongCatTestData.RelRms(values, Values(expected));
                output.WriteLine(FormattableString.Invariant($"{reason}, {weight.Shape}, call {i + 1}: against the dense BF16 linear {rel:E3}, against the CPU {LongCatTestData.RelRms(values, cpu):E3}"));
                Assert.True(rel <= DenseBound, $"{reason}: the fallback differs from the dense BF16 linear by {rel:E3}");
                if (first is null) first = values;
                else Assert.True(first.AsSpan().SequenceEqual(values), $"{reason}: two fallback calls differ");
            }
            string[] mine = _warnings.Where(m => m.Contains($"int8_tensorwise weight {weight.Shape} ", StringComparison.Ordinal)).ToArray();
            Assert.True(mine.Length == 1, $"{reason}: expected one warning for {weight.Shape}, got {mine.Length}: {string.Join(" | ", mine)}");
            Assert.Contains("on the HOST", mine[0], StringComparison.Ordinal);
            Assert.Contains(reason, mine[0], StringComparison.Ordinal);
            backend.FreeWeights([weight, dense, bias]);
        }
        Assert.Equal(4, backend.HostDequantCount - before);
        backend.ResetHostDequantCount();
        Assert.Equal(0, backend.HostDequantCount);
    }

    private static Tensor Int8Weight(int rows, int seed, bool fullPrecision, int group, out Tensor scale)
    {
        Random rng = new(seed);
        Tensor weight = new(new TensorShape(rows, Columns), DType.I8);
        Span<byte> levels = weight.AsSpan<byte>();
        for (int i = 0; i < levels.Length; i++)
            levels[i] = unchecked((byte)(sbyte)rng.Next(-127, 128));
        scale = new Tensor(new TensorShape(rows), DType.F32);
        Span<float> scales = scale.AsSpan<float>();
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (float)(0.001 + 0.01 * rng.NextDouble());
        weight.QuantInfo = new QuantWeightInfo
        {
            Format = "int8_tensorwise", RowScale = scale, FullPrecisionMatMul = fullPrecision, ConvRotGroupSize = group,
        };
        return weight;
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
