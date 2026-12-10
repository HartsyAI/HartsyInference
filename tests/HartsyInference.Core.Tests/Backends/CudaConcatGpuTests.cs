using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>CUDA <see cref="CudaBackend.Concat"/> off the first axis, against a host byte copy: many rows take one strided copy per
/// input, few rows the per-row copies, and two F32/F16 inputs the dedicated kernel.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudaConcatGpuTests
{
    public static TheoryData<int[], int[][], int, DType> Cases => new()
    {
        // The FastFrames refiner head: three [S, 768] rows joined on the last axis.
        { [1560, 2304], [[1560, 768], [1560, 768], [1560, 768]], 1, DType.F32 },
        // A middle axis with an inner extent, unequal widths, half-precision elements.
        { [7, 9, 5], [[7, 2, 5], [7, 4, 5], [7, 3, 5]], 1, DType.F16 },
        // Four inputs, byte-wide elements.
        { [33, 10], [[33, 1], [33, 2], [33, 3], [33, 4]], 1, DType.I8 },
        // An empty input among non-empty ones writes no band.
        { [40, 12], [[40, 4], [40, 0], [40, 8]], 1, DType.F32 },
        { [2, 8], [[2, 4], [2, 0], [2, 4]], 1, DType.F32 },
        // Few rows: the per-row copies.
        { [2, 12], [[2, 4], [2, 4], [2, 4]], 1, DType.F32 },
        // Two inputs: the dedicated kernel.
        { [300, 64], [[300, 16], [300, 48]], 1, DType.F32 },
    };

    [CudaTheory]
    [MemberData(nameof(Cases))]
    public void MatchesAHostByteCopy(int[] outputDims, int[][] inputDims, int dim, DType dtype)
    {
        using CudaBackend cuda = new(0, PtxDirectory());
        Tensor[] inputs = new Tensor[inputDims.Length];
        try
        {
            for (int t = 0; t < inputs.Length; t++)
                inputs[t] = Pattern(Shape(inputDims[t]), dtype, seed: t + 1);
            using Tensor actual = new(Shape(outputDims), dtype);
            cuda.Concat(actual, inputs, dim);
            cuda.Sync();
            Assert.Equal(Expected(outputDims, inputs, dim, dtype.SizeInBytes), actual.AsReadOnlySpan<byte>().ToArray());
        }
        finally
        {
            foreach (Tensor? t in inputs)
                t?.Dispose();
        }
    }

    private static TensorShape Shape(int[] dims) => new(Array.ConvertAll(dims, d => (long)d));

    /// <summary>The concat on the host, byte by byte: each outer row is every input's row band in turn.</summary>
    private static byte[] Expected(int[] outputDims, Tensor[] inputs, int dim, int elementSize)
    {
        long outer = 1, inner = elementSize;
        for (int d = 0; d < dim; d++) outer *= outputDims[d];
        for (int d = dim + 1; d < outputDims.Length; d++) inner *= outputDims[d];
        List<byte> result = [];
        for (long row = 0; row < outer; row++)
        {
            foreach (Tensor input in inputs)
            {
                int band = (int)(input.Shape[dim] * inner);
                if (band == 0)
                    continue;
                result.AddRange(input.AsReadOnlySpan<byte>().Slice((int)(row * band), band).ToArray());
            }
        }
        return [.. result];
    }

    /// <summary>Distinct bytes per element and per input, so a misplaced band shows.</summary>
    private static Tensor Pattern(TensorShape shape, DType dtype, int seed)
    {
        Tensor tensor = new(shape, dtype);
        if (tensor.ElementCount == 0)
            return tensor;   // no host buffer exists for an empty tensor
        Span<byte> bytes = tensor.AsSpan<byte>();
        for (int i = 0; i < bytes.Length; i++)
            bytes[i] = (byte)(i * 31 + seed * 97 + (i >> 8));
        if (dtype == DType.F16 || dtype == DType.F32)
        {
            // Keep every value finite and not a NaN pattern: clear the top exponent bit of each element.
            int size = dtype.SizeInBytes;
            for (int i = size - 1; i < bytes.Length; i += size)
                bytes[i] &= 0x3F;
        }
        return tensor;
    }

    private static string PtxDirectory()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate))
                return candidate;
        }
        throw new DirectoryNotFoundException("Could not find src/HartsyInference.Cuda/Ptx above the test binary.");
    }

    /// <summary>A theory reported as skipped, never passed, when no CUDA device opens.</summary>
    private sealed class CudaTheoryAttribute : TheoryAttribute
    {
        public CudaTheoryAttribute()
        {
            if (!CudaContext.IsAvailable()) Skip = "SKIPPED: CUDA unavailable.";
        }
    }
}
