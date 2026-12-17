using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests;

/// <summary>The fused GGUF dequant to BF16 (<c>dequant_gguf_to_bf16</c>) against the route it replaces, dequant to F16 and then the in-place F16 to BF16 cast, compared byte for byte
/// on the device: random packed bytes of every type the fused kernels serve (every byte value in every field, so scales and minimums that are NaN, infinite and subnormal are
/// covered), and, env-gated, every tensor of those types in real GGUF files. The same value must come out of both routes, or the BF16 GEMM downstream sees a different weight.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class GgufDequantBf16GpuTests(ITestOutputHelper log)
{
    private static readonly DType[] Served = [DType.Q8_0, DType.Q4_0, DType.Q5_0, DType.Q4_K, DType.Q5_K, DType.Q6_K];

    public static IEnumerable<object[]> Types() => Served.Select(static t => new object[] { t.Name });

    private static DType ByName(string name) => Served.Single(t => t.Name == name);

    [CudaDeviceFact]
    public void TheFusedKernels_AreTheOnesTheBackendBinds()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();

        Assert.True(Served.OrderBy(static t => t.Name).SequenceEqual(backend.Kernels!.GgufDequantBf16Types.OrderBy(static t => t.Name)));
    }

    [Theory]
    [MemberData(nameof(Types))]
    [Trait("Category", "GpuIntegration")]
    public void RandomPackedBytes_GiveTheSameBf16Bytes_AsDequantThenCast(string typeName)
    {
        if (GpuDevices.CudaFailure is { } failure)
        {
            log.WriteLine($"SKIPPED: no usable CUDA device ({failure}).");
            return;
        }
        DType dtype = ByName(typeName);
        using CudaBackend backend = GpuDevices.OpenCuda();
        foreach (int blocks in new[] { 1, 3, 4096, 20000 })
        {
            int elements = blocks * dtype.BlockElementCount;
            if (elements % 8 != 0) continue;
            byte[] packed = new byte[(long)blocks * dtype.ComputeByteCount(dtype.BlockElementCount)];
            new Random(1000 + blocks).NextBytes(packed);
            (long differing, long total) = Compare(backend, dtype, packed, elements);
            log.WriteLine($"{typeName}, {blocks} blocks ({elements} elements): {differing} of {total} bytes differ");
            Assert.Equal(0, differing);
        }
    }

    [Theory]
    [MemberData(nameof(Types))]
    public void RealisticScales_GiveTheSameBf16Bytes_AsDequantThenCast(string typeName)
    {
        if (GpuDevices.CudaFailure is { } failure)
        {
            log.WriteLine($"SKIPPED: no usable CUDA device ({failure}).");
            return;
        }
        DType dtype = ByName(typeName);
        using CudaBackend backend = GpuDevices.OpenCuda();
        int blockBytes = (int)dtype.ComputeByteCount(dtype.BlockElementCount);
        int blocks = 8192;
        byte[] packed = new byte[blocks * blockBytes];
        Random rng = new(77);
        rng.NextBytes(packed);
        // Finite F16 scales of weight-like size in the two header slots every type starts with (d, and dmin for the K types); Q6_K keeps d at its end.
        for (int b = 0; b < blocks; b++)
        {
            int at = b * blockBytes;
            WriteHalf(packed, dtype == DType.Q6_K ? at + 208 : at, (float)((rng.NextDouble() - 0.5) * 0.02));
            if (dtype == DType.Q4_K || dtype == DType.Q5_K) WriteHalf(packed, at + 2, (float)(rng.NextDouble() * 0.01));
        }
        (long differing, long total) = Compare(backend, dtype, packed, blocks * dtype.BlockElementCount);
        log.WriteLine($"{typeName}, realistic scales, {total / 2} elements: {differing} of {total} bytes differ");
        Assert.Equal(0, differing);
    }

    [CudaDeviceFact]
    public void AnUnalignedOutput_FallsBackToTheTwoKernelRoute()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        CudaKernels kernels = backend.Kernels!;
        ulong buffer = CudaMemory.Allocate(1 << 16);
        try
        {
            bool served = kernels.TryLaunchGgufDequantToBf16(DType.Q8_0, buffer + 2, buffer, 256, backend.Stream.Handle);
            bool serves = kernels.TryLaunchGgufDequantToBf16(DType.Q8_0, buffer, buffer + 4096, 256, backend.Stream.Handle);
            bool badCount = kernels.TryLaunchGgufDequantToBf16(DType.Q8_0, buffer, buffer + 4096, 36, backend.Stream.Handle);
            backend.Stream.Synchronize();
            Assert.False(served);
            Assert.True(serves);
            Assert.False(badCount);
        }
        finally
        {
            CudaMemory.Free(buffer);
        }
    }

    [RealWeightsFact("GGUF_BF16_FILE_A")]
    public void RealTensors_OfTheFirstFile_GiveTheSameBf16Bytes() => CompareFile(Environment.GetEnvironmentVariable("GGUF_BF16_FILE_A")!);

    [RealWeightsFact("GGUF_BF16_FILE_B")]
    public void RealTensors_OfTheSecondFile_GiveTheSameBf16Bytes() => CompareFile(Environment.GetEnvironmentVariable("GGUF_BF16_FILE_B")!);

    private void CompareFile(string path)
    {
        if (GpuDevices.CudaFailure is { } failure)
        {
            log.WriteLine($"SKIPPED: no usable CUDA device ({failure}).");
            return;
        }
        using CudaBackend backend = GpuDevices.OpenCuda();
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(path);
        Dictionary<string, (int Tensors, long Elements, long Bytes)> byType = [];
        foreach ((string name, Tensor tensor) in file.Weights)
        {
            if (!Served.Contains(tensor.DType) || tensor.ElementCount % 8 != 0) continue;
            long elements = tensor.ElementCount;
            (long differing, long total) = CompareTensor(backend, tensor, elements);
            Assert.True(differing == 0, $"{name} ({tensor.DType.Name}): {differing} of {total} bytes differ");
            (int count, long e, long b) = byType.GetValueOrDefault(tensor.DType.Name);
            byType[tensor.DType.Name] = (count + 1, e + elements, b + total);
        }
        foreach ((string type, (int tensors, long elements, long bytes)) in byType)
        {
            log.WriteLine($"{Path.GetFileName(path)}: {type}: {tensors} tensors, {elements} elements, {bytes} BF16 bytes compared, 0 differ");
        }
        Assert.NotEmpty(byType);
    }

    private static unsafe (long Differing, long Total) CompareTensor(CudaBackend backend, Tensor tensor, long elements) =>
        Compare(backend, tensor.DType, (byte*)tensor.DataPointer, elements);

    /// <summary>Runs both routes on the same packed bytes and returns how many of the BF16 output bytes differ.</summary>
    private static unsafe (long Differing, long Total) Compare(CudaBackend backend, DType dtype, byte[] packed, long elements)
    {
        fixed (byte* p = packed) return Compare(backend, dtype, p, elements);
    }

    /// <summary>The same over packed bytes at <paramref name="packed"/>, in slices of whole quant blocks so a tensor of any size fits the buffers (a slice is 32 Mi elements at most).</summary>
    private static unsafe (long Differing, long Total) Compare(CudaBackend backend, DType dtype, byte* packed, long elements)
    {
        CudaKernels kernels = backend.Kernels!;
        nint stream = backend.Stream.Handle;
        long block = dtype.BlockElementCount;
        long slice = Math.Max(block, (32L << 20) / block * block);
        long blockBytes = dtype.ComputeByteCount(dtype.BlockElementCount);
        long differing = 0;
        ulong input = CudaMemory.Allocate((nuint)(slice / block * blockBytes));
        ulong viaF16 = CudaMemory.Allocate((nuint)(slice * 2));
        ulong fused = CudaMemory.Allocate((nuint)(slice * 2));
        byte[] a = new byte[slice * 2], b = new byte[slice * 2];
        try
        {
            for (long start = 0; start < elements; start += slice)
            {
                int count = (int)Math.Min(slice, elements - start);
                long outBytes = (long)count * 2;
                CudaMemory.CopyHostToDevice(input, packed + start / block * blockBytes, (nuint)(count / block * blockBytes));
                kernels.LaunchGgufDequantToF16(dtype, viaF16, input, count, stream);
                kernels.LaunchCastF16ToBf16InPlace(viaF16, count, stream);
                Assert.True(kernels.TryLaunchGgufDequantToBf16(dtype, fused, input, count, stream), $"{dtype.Name} was not served by the fused kernel");
                backend.Stream.Synchronize();
                fixed (byte* pa = a) CudaMemory.CopyDeviceToHost(pa, viaF16, (nuint)outBytes);
                fixed (byte* pb = b) CudaMemory.CopyDeviceToHost(pb, fused, (nuint)outBytes);
                for (long i = 0; i < outBytes; i++) if (a[i] != b[i]) differing++;
            }
            return (differing, elements * 2);
        }
        finally
        {
            CudaMemory.Free(input);
            CudaMemory.Free(viaF16);
            CudaMemory.Free(fused);
        }
    }

    private static void WriteHalf(byte[] bytes, int at, float value)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)value);
        bytes[at] = (byte)(bits & 0xFF);
        bytes[at + 1] = (byte)(bits >> 8);
    }
}
