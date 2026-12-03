using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A partial scatter (<see cref="StridedCopies.ScatterAxis"/>) into an output that was never touched on the host gives the kernel a zero-filled device buffer instead of uploading the output's
/// zeroed host buffer (<c>CudaBackend.RunLayout</c>, <c>GpuTransferHelper.CopyToDeviceForPartialWrite</c>); nothing observable changes: the device read, the host read and the CPU result agree, an output the
/// host already wrote keeps what it held, and a second scatter into the same output carries the first.</summary>
public sealed class CudaPartialScatterTests
{
    private static Tensor Filled(TensorShape shape, float start)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = start + i * 0.25f;
        return t;
    }

    private static string Dump()
    {
        string path = Path.Combine(Path.GetTempPath(), $"scatter-profile-{Guid.NewGuid():N}.txt");
        NvtxRange.DumpProfile(path);
        string text = File.Exists(path) ? File.ReadAllText(path) : "";
        if (File.Exists(path)) File.Delete(path);
        return text;
    }

    private static int Calls(string table, string op)
    {
        foreach (string line in table.Split('\n'))
        {
            string[] cells = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (cells.Length >= 4 && cells[0] == op && int.TryParse(cells[1], out int calls)) return calls;
        }
        return 0;
    }

    [CudaDeviceFact]
    public void AFreshOutputScatteredIntoInPartUploadsNoZerosAndEveryReadAgreesWithTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        // [1, 4096, 8, 32] F32 is 4 MiB (an upload of it would be an H2D_BIG); the two chunks are 512 KiB each (H2D_SMALL).
        TensorShape whole = new(1L, 4096, 8, 32), part = new(1L, 512, 8, 32);
        using Tensor a = Filled(part, 1f), b = Filled(part, -7f);
        using Tensor cudaOut = new(whole, DType.F32);
        using Tensor cpuOut = new(whole, DType.F32);
        // Dirty the device pool first: a 4 MiB buffer is filled with non-zero values and freed, so the scatter's fresh output is likely to reuse it. A dropped zero-fill would leave these
        // values in the unwritten rows, and the comparison with the CPU below would fail.
        using (Tensor junkA = Filled(whole, 5f), junkB = Filled(whole, 7f), junk = new(whole, DType.F32))
        {
            cuda.Add(junk, junkA, junkB);
            Assert.Equal(12f, junk.AsReadOnlySpan<float>()[0]);
        }
        cuda.Sync();
        try
        {
            NvtxRange.ResetProfile();
            KnobStore.Set(EngineKnobs.Profile, true);
            StridedCopies.ScatterAxis(cuda, cudaOut, a, 1, 100);
            StridedCopies.ScatterAxis(cuda, cudaOut, b, 1, 2000);
            // A device read of the output (an op reading it) before any host read.
            using Tensor doubled = new(whole, DType.F32);
            cuda.Add(doubled, cudaOut, cudaOut);
            string table = Dump();
            Assert.Equal(0, Calls(table, "H2D_BIG"));

            StridedCopies.ScatterAxis(cpu, cpuOut, a, 1, 100);
            StridedCopies.ScatterAxis(cpu, cpuOut, b, 1, 2000);
            using Tensor cpuDoubled = new(whole, DType.F32);
            cpu.Add(cpuDoubled, cpuOut, cpuOut);

            // The host read after the device ops sees the written data and zeros elsewhere, as the CPU does.
            Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
            Assert.True(cpuDoubled.AsReadOnlySpan<float>().SequenceEqual(doubled.AsReadOnlySpan<float>()));
            Assert.Equal(0f, cudaOut.AsReadOnlySpan<float>()[0]);
            Assert.Equal(1f, cudaOut.AsReadOnlySpan<float>()[100 * 8 * 32]);
        }
        finally
        {
            KnobStore.ResetOverrides();
            NvtxRange.ResetProfile();
        }
    }

    [CudaDeviceFact]
    public void AnOutputTheHostAlreadyWroteKeepsItsContentsThroughAPartialScatter()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 1024, 8, 32), part = new(1L, 128, 8, 32);
        using Tensor a = Filled(part, 3f);
        using Tensor cudaOut = Filled(whole, 100f);   // host buffer materialised and non-zero
        using Tensor cpuOut = Filled(whole, 100f);

        StridedCopies.ScatterAxis(cuda, cudaOut, a, 1, 64);
        StridedCopies.ScatterAxis(cpu, cpuOut, a, 1, 64);

        Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
        Assert.Equal(100f, cudaOut.AsReadOnlySpan<float>()[0]);
    }

    [CudaDeviceFact]
    public void AnOutputOnlyReadOnTheHostBeforeTheScatterIsStillZeroThere()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 512, 8, 32), part = new(1L, 64, 8, 32);
        using Tensor a = Filled(part, 9f);
        using Tensor cudaOut = new(whole, DType.F32);
        using Tensor cpuOut = new(whole, DType.F32);
        Assert.Equal(0f, cudaOut.AsReadOnlySpan<float>()[5]);   // materialises the zeroed host buffer: the upload path, as before

        StridedCopies.ScatterAxis(cuda, cudaOut, a, 1, 32);
        StridedCopies.ScatterAxis(cpu, cpuOut, a, 1, 32);

        Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
    }

    [CudaDeviceFact]
    public void AnOutputADeviceOpAlreadyWroteKeepsItsDataThroughAPartialScatter()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 1024, 8, 32), part = new(1L, 128, 8, 32);
        using Tensor a = Filled(part, 3f);
        using Tensor x = Filled(whole, 1f), y = Filled(whole, 2f);
        using Tensor cudaOut = new(whole, DType.F32);   // never touched on the host, but a device op writes it first: its data lives only on the device
        using Tensor cpuOut = new(whole, DType.F32);
        cuda.Add(cudaOut, x, y);
        cpu.Add(cpuOut, x, y);

        StridedCopies.ScatterAxis(cuda, cudaOut, a, 1, 64);
        StridedCopies.ScatterAxis(cpu, cpuOut, a, 1, 64);

        Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
        Assert.Equal(3f, cudaOut.AsReadOnlySpan<float>()[0]);   // 1 + 2 outside the scattered rows
    }

    [CudaDeviceFact]
    public void AnF16FreshOutputIsZeroOutsideTheScatteredRows()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 512, 8, 32), part = new(1L, 64, 8, 32);
        using Tensor a = new(part, DType.F16);
        Span<Half> values = a.AsSpan<Half>();
        for (int i = 0; i < values.Length; i++) values[i] = (Half)(1 + i % 7);
        using Tensor cudaOut = new(whole, DType.F16);
        using Tensor cpuOut = new(whole, DType.F16);

        StridedCopies.ScatterAxis(cuda, cudaOut, a, 1, 32);
        StridedCopies.ScatterAxis(cpu, cpuOut, a, 1, 32);

        Assert.True(cpuOut.AsReadOnlySpan<Half>().SequenceEqual(cudaOut.AsReadOnlySpan<Half>()));
        Assert.Equal((Half)0, cudaOut.AsReadOnlySpan<Half>()[0]);
    }

    private static void Accumulate(IBackend backend, Tensor output, Tensor input, int axis, long start)
        => backend.AccumulateStrided(output, input, StridedCopySpec.Scatter(StridedView.Of(output.Shape).Slice(axis, start, input.Shape[axis])));

    [CudaDeviceFact]
    public void AccumulatingIntoANeverWrittenOutputGivesTheInputAndZerosElsewhere()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 512, 8, 32), part = new(1L, 64, 8, 32);
        using Tensor a = Filled(part, 2f);
        using Tensor cudaOut = new(whole, DType.F32);
        using Tensor cpuOut = new(whole, DType.F32);

        Accumulate(cuda, cudaOut, a, 1, 32);
        Accumulate(cpu, cpuOut, a, 1, 32);

        Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
        Assert.Equal(0f, cudaOut.AsReadOnlySpan<float>()[0]);
        Assert.Equal(2f, cudaOut.AsReadOnlySpan<float>()[32 * 8 * 32]);   // zero plus the input
    }

    [CudaDeviceFact]
    public void AccumulatingIntoADeviceWrittenOutputAddsToWhatIsThere()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        TensorShape whole = new(1L, 512, 8, 32), part = new(1L, 64, 8, 32);
        using Tensor a = Filled(part, 2f);
        using Tensor x = Filled(whole, 1f), y = Filled(whole, 3f);
        using Tensor cudaOut = new(whole, DType.F32);   // never touched on the host; a device op writes it first
        using Tensor cpuOut = new(whole, DType.F32);
        cuda.Add(cudaOut, x, y);
        cpu.Add(cpuOut, x, y);

        Accumulate(cuda, cudaOut, a, 1, 32);
        Accumulate(cpu, cpuOut, a, 1, 32);

        Assert.True(cpuOut.AsReadOnlySpan<float>().SequenceEqual(cudaOut.AsReadOnlySpan<float>()));
        // Filled() ramps by 0.25 per element, so element i of x + y is 4 + 0.5 i; the accumulated rows start at element 32 x 8 x 32 = 8,192 and add the input's first element (2).
        Assert.Equal(4f, cudaOut.AsReadOnlySpan<float>()[0]);
        Assert.Equal(4f + 0.5f * 8192 + 2f, cudaOut.AsReadOnlySpan<float>()[32 * 8 * 32]);
    }
}
