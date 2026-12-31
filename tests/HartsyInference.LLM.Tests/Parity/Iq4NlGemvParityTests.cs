using System.Diagnostics;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Checks IQ4_NL projection against scalar F32 rows and each batch against independent decode calls.</summary>
public sealed class Iq4NlGemvParityTests(ITestOutputHelper log)
{
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void DecodeCoversBothNibbleHalvesBiasRowTailsAndExpertShapes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        foreach ((int rows, int width) in new[] { (1, 32), (1, 64), (17, 96), (2304, 1152), (2304, 2304) })
        {
            using Tensor weight = Packed(rows, width);
            using Tensor bias = new(new TensorShape(rows), DType.F32);
            for (int i = 0; i < rows; i++) bias.AsSpan<float>()[i] = i % 13 * 0.03125f;
            Check(cuda, weight, null);
            Check(cuda, weight, bias);
        }
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void RoutedBatchesMatchIndependentDecodeBitsIncludingTailsAndCancellation()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        foreach ((int rows, int width) in new[] { (1, 32), (17, 96), (31, 160), (2304, 1152), (2304, 2304) })
        {
            using Tensor weight = Packed(rows, width);
            using Tensor bias = new(new TensorShape(rows), DType.F32);
            for (int i = 0; i < rows; i++) bias.AsSpan<float>()[i] = (i % 19 - 9) * 0.03125f;
            CheckBatches(cuda, weight, null, checkFallback: true);
            CheckBatches(cuda, weight, bias, checkFallback: true);
        }
    }

    private static void CheckBatches(CudaBackend cuda, Tensor weight, Tensor? bias, bool checkFallback)
    {
        int rows = checked((int)weight.Shape[0]), width = checked((int)weight.Shape[1]);
        using Tensor inputs = new(new TensorShape(9, width), DType.F32);
        using Tensor expected = new(new TensorShape(9, rows), DType.F32);
        Span<float> x = inputs.AsSpan<float>();
        x.Clear();
        // Opposite signs, large and tiny magnitudes, and both sides of packed nibble and block boundaries.
        for (int i = 0; i < width; i++)
        {
            x[i] = (i & 1) == 0 ? 1.0000001f : -1f;
            x[width + i] = (i % 7 - 3) * 4096f;
            x[2 * width + i] = (i % 5 - 2) * 0.000001f;
            x[8 * width + i] = (i % 13 - 6) * 0.5f;
        }
        x[3 * width + 15] = 3f;
        x[4 * width + 16] = -4f;
        x[5 * width + 31] = 5f;
        x[7 * width - 1] = -6f;
        x[7 * width] = 7f;
        for (int i = 0; i < 8; i++)
        {
            using Tensor one = inputs.SliceRows(i, 1);
            using Tensor projected = new(new TensorShape(1, rows), DType.F32);
            cuda.Linear(projected, one, weight, bias);
            projected.AsReadOnlySpan<float>().CopyTo(expected.AsSpan<float>()[(i * rows)..]);
        }
        for (int count = 2; count <= (checkFallback ? 9 : 8); count++)
        {
            using Tensor input = inputs.SliceRows(0, count);
            using Tensor output = new(new TensorShape(count, rows), DType.F32);
            // Beyond eight, compare to the unfused GEMM used for the entire row range.
            if (count == 9) cuda.LinearWeightRows(expected, input, weight, bias, 0, rows);
            cuda.Linear(output, input, weight, bias);
            Assert.True(output.AsReadOnlySpan<int>().SequenceEqual(expected.AsReadOnlySpan<int>()[..(count * rows)]),
                $"IQ4_NL mismatch for {count} inputs and [{rows}, {width}] weights, bias={bias is not null}.");
        }
    }

    [RealWeightsFact("INKLING2_IQ4_NL_GGUF")]
    [Trait("Category", "GpuIntegration")]
    public void EveryIq4NlMatrixInTheCheckpoint() => CheckFile(batches: false);

    [RealWeightsFact("INKLING2_IQ4_NL_GGUF")]
    [Trait("Category", "GpuIntegration")]
    public void EveryRoutedBatchMatchesIndividualDecodeAcrossTheCheckpoint() => CheckFile(batches: true);

    private void CheckFile(bool batches)
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using GgufLoader file = new();
        file.Load(Environment.GetEnvironmentVariable("INKLING2_IQ4_NL_GGUF")!);
        int matrices = 0;
        foreach ((string name, GgufTensorDescriptor desc) in file.Descriptors)
        {
            if (desc.DType != DType.IQ4_NL || desc.Shape.Rank < 2) continue;
            using Tensor source = file.GetTensor(name);
            long width = source.Shape[0], rows = source.Shape[1];
            using Tensor flat = source.Reshape(new TensorShape(source.ElementCount / width, width));
            for (long first = 0; first < flat.Shape[0]; first += rows)
            {
                using Tensor matrix = flat.SliceRows(first, rows);
                if (batches)
                {
                    cuda.PreloadWeights([matrix]);
                    try { CheckBatches(cuda, matrix, null, checkFallback: false); }
                    finally { cuda.FreeWeights([matrix]); }
                }
                else Check(cuda, matrix, null);
                matrices++;
            }
        }
        log.WriteLine($"Checked {matrices} IQ4_NL matrices.");
        Assert.True(matrices > 0);
    }

    private static void Check(CudaBackend cuda, Tensor weight, Tensor? bias)
    {
        int rows = checked((int)weight.Shape[0]), width = checked((int)weight.Shape[1]);
        using Tensor dense = GgufDequantizer.Dequantize(weight, DType.F32);
        // Larger batches expand four quant blocks per CTA. Check its F16 results separately
        // from the packed F32 decode below, including the last one, two or three warps.
        using Tensor expanded = cuda.DequantizeToF32(weight);
        ReadOnlySpan<float> widened = expanded.AsReadOnlySpan<float>();
        using Tensor input = new(new TensorShape(1, 1, width), DType.F32);
        using Tensor output = new(new TensorShape(1, 1, rows), DType.F32);
        Span<float> x = input.AsSpan<float>();
        Random rng = new(211 + width);
        for (int j = 0; j < x.Length; j++) x[j] = rng.NextSingle() * 2 - 1;
        cuda.Linear(output, input, weight, bias);
        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
        for (int i = 0; i < rows; i++)
        {
            ReadOnlySpan<float> row = dense.AsReadOnlySpan<float>().Slice(i * width, width);
            double dot = bias is null ? 0 : bias.AsReadOnlySpan<float>()[i];
            double magnitude = Math.Abs(dot);
            for (int j = 0; j < width; j++)
            {
                if (bias is null && widened[i * width + j] != (float)(Half)row[j])
                    Assert.Fail($"IQ4_NL expansion mismatch at row {i}, column {j} of [{rows}, {width}].");
                double value = (double)row[j] * x[j];
                dot += value;
                magnitude += Math.Abs(value);
            }
            // Each lane accumulates width / 32 products before five pairwise sums, then adds the optional bias.
            double tolerance = Math.Max(1e-7, (width / 32 + 7) * Math.ScaleB(1.0, -24) * magnitude);
            Assert.InRange(Math.Abs(actual[i] - dot), 0, tolerance);
        }
    }

    private static Tensor Packed(int rows, int width)
    {
        Tensor source = new(new TensorShape(rows, width), DType.IQ4_NL);
        Span<byte> bytes = source.AsSpan<byte>();
        Random rng = new(57 + rows);
        rng.NextBytes(bytes);
        for (int i = 0; i < bytes.Length; i += DType.IQ4_NL.BlockByteSize)
            BitConverter.TryWriteBytes(bytes[i..], (Half)((rng.NextSingle() - 0.5f) * 0.005f));
        return source;
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void ComparePackedDecodeWithTransientDequantization()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.CacheWeightCasts = false;
        foreach (int width in new[] { 1152, 2304 })
        foreach (int batch in new[] { 1, 2, 3, 4, 5, 8 })
        {
            const int Rows = 2304, Calls = 100;
            using Tensor weight = Packed(Rows, width);
            using Tensor x = new(new TensorShape(batch, width), DType.F32);
            using Tensor y = new(new TensorShape(batch, Rows), DType.F32);
            x.AsSpan<float>().Fill(0.125f);
            cuda.PreloadWeights([weight]);
            try
            {
                // Full row ranges bypass fused GEMV and take the existing unpack plus GEMM path.
                foreach (bool direct in new[] { false, true, false, true })
                {
                    void Project()
                    {
                        if (direct) cuda.Linear(y, x, weight, null);
                        else cuda.LinearWeightRows(y, x, weight, null, 0, Rows);
                    }
                    for (int i = 0; i < 10; i++) Project();
                    cuda.Sync();
                    Stopwatch clock = Stopwatch.StartNew();
                    for (int i = 0; i < Calls; i++) Project();
                    cuda.Sync();
                    log.WriteLine($"IQ4_NL [{Rows}, {width}], M={batch}, direct={direct}, {clock.Elapsed.TotalMicroseconds / Calls:F2} us/call.");
                }
            }
            finally
            {
                cuda.FreeWeights([weight]);
            }
        }
    }
}
