using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class ResidualRmsNormStorageTests
{
    [CudaDeviceFact]
    public void InPlaceNormReleasesARepeatedResidentInputOnce()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        const float eps = 1e-6f;
        using Tensor seed = new(new TensorShape(512), DType.F32);
        for (int i = 0; i < seed.ElementCount; i++) seed.AsSpan<float>()[i] = 0.25f + (i % 11) * 0.0625f;
        using Tensor resident = new(seed.Shape, DType.F32);
        using Tensor source = new(seed.Shape, DType.F32);
        using Tensor expected = new(seed.Shape, DType.F32);
        using Tensor expectedSum = new(seed.Shape, DType.F32);
        using Tensor sum = new(seed.Shape, DType.F32);
        cpu.Add(source, seed, seed);
        cpu.RmsNorm(expected, source, source, eps);
        cuda.Add(resident, seed, seed);
        Assert.False(resident.HostBytesCurrent);
        cuda.RmsNorm(resident, resident, resident, eps);
        Assert.False(resident.HostBytesCurrent);
        AssertClose(expected, resident);

        cpu.AddRmsNorm(expectedSum, expected, source, source, source, eps);
        cuda.Add(resident, seed, seed);
        Assert.False(resident.HostBytesCurrent);
        cuda.AddRmsNorm(sum, resident, resident, resident, resident, eps);
        Assert.False(resident.HostBytesCurrent);
        AssertClose(expectedSum, sum);
        AssertClose(expected, resident);

        cpu.RmsNormAdd(expected, source, source, source, eps);
        cuda.Add(resident, seed, seed);
        Assert.False(resident.HostBytesCurrent);
        cuda.RmsNormAdd(resident, resident, resident, resident, eps);
        Assert.False(resident.HostBytesCurrent);
        AssertClose(expected, resident);

        static void AssertClose(Tensor reference, Tensor actual)
        {
            ReadOnlySpan<float> want = reference.AsReadOnlySpan<float>();
            ReadOnlySpan<float> got = actual.AsReadOnlySpan<float>();
            for (int i = 0; i < want.Length; i++)
                Assert.InRange(MathF.Abs(got[i] - want[i]), 0f, 0.0001f);
        }
    }

    [CudaDeviceFact]
    public void CudaResidualNormsRespectTheNormalizedOutputType()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        CheckMixedOutputs(backend);
    }

    [VulkanF16DeviceFact]
    public void VulkanResidualNormsRespectTheNormalizedOutputType()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        CheckMixedOutputs(backend);
    }

    private static void CheckMixedOutputs(IBackend backend)
    {
        const int width = 512;
        const float eps = 1e-6f;
        using IBackend cpu = new CpuBackend();
        using Tensor a = new(new TensorShape(1, width), DType.F32);
        using Tensor b = new(a.Shape, DType.F32);
        using Tensor weight = new(new TensorShape(width), DType.F32);
        for (int i = 0; i < width; i++)
        {
            a.AsSpan<float>()[i] = MathF.Cos(i * 0.21f);
            b.AsSpan<float>()[i] = MathF.Sin(i * 0.37f);
            weight.AsSpan<float>()[i] = 0.5f + (i % 9) * 0.125f;
        }
        for (int mode = 0; mode < 3; mode++)
        {
            using Tensor resid = new(a.Shape, DType.F32);
            using Tensor output = new(a.Shape, DType.F16);
            using Tensor expectedResid = new(a.Shape, DType.F32);
            using Tensor expected = new(a.Shape, DType.F32);
            using Tensor readback = new(a.Shape, DType.F32);
            if (mode == 2)
            {
                cpu.NormAddRmsNormEmitQ8(expectedResid, expected, a, b, weight, weight, eps);
                backend.NormAddRmsNormEmitQ8(resid, output, a, b, weight, weight, eps);
            }
            else
            {
                cpu.AddRmsNorm(expectedResid, expected, a, b, weight, eps);
                if (mode == 0) backend.AddRmsNorm(resid, output, a, b, weight, eps);
                else backend.AddRmsNormEmitQ8(resid, output, a, b, weight, eps);
            }

            // Cast on the device so even a broken F32 cache entry never downloads into the smaller F16 storage.
            backend.CastToF32(readback, output);
            ReadOnlySpan<float> actual = readback.AsReadOnlySpan<float>();
            ReadOnlySpan<float> residual = resid.AsReadOnlySpan<float>();
            for (int i = 0; i < width; i++)
            {
                Assert.InRange(MathF.Abs(actual[i] - expected.AsReadOnlySpan<float>()[i]), 0, 0.003f);
                Assert.InRange(MathF.Abs(residual[i] - expectedResid.AsReadOnlySpan<float>()[i]), 0, 0.0001f);
            }
        }
    }
}
