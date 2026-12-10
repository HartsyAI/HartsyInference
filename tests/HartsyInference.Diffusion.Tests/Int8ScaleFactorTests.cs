using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary><see cref="Tensor.Fp8ScaleFactor"/> on an <c>int8_tensorwise</c> weight multiplies the product and leaves the bias alone, as it
/// does on a dense weight. The Z-Image and Ideogram 4 blocks set it to 1/64 on the projections whose raw output can pass F16's range and give
/// the RMSNorm that follows a matching epsilon, so a route that drops the factor runs the projection undamped. Synthetic weights only.</summary>
public sealed class Int8ScaleFactorTests
{
    private const int Tokens = 64, Columns = 256, Rows = 128;
    private const float Factor = 1f / 64f;

    /// <summary>Each CUDA route with the host dequants its two calls (plain and damped) cost.</summary>
    private static readonly (string Name, Func<IBackend, Tensor, Tensor, Tensor?, DType, float[]> Run, int HostDequants)[] Routes =
        [("single", Single, 0), ("grouped", Grouped, 0), ("refused row range", RefusedRange, 2)];

    [Fact]
    public void TheCpuKernelAppliesTheFactor()
    {
        using CpuBackend backend = new();
        // The CPU kernel takes unrotated int8 weights only.
        AssertFactorApplied(backend, group: 0, DType.F32, withBias: true, Single);
    }

    /// <summary>The resident chain (single and grouped calls, F32 and F16, with and without the ConvRot rotation), and a row range whose offset
    /// the chain refuses, which dequantizes on the host.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void EveryCudaRouteAppliesTheFactor()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        List<string> failures = [];
        foreach (int group in new[] { 0, 64 })
        {
            foreach (DType io in new[] { DType.F32, DType.F16 })
            {
                foreach ((string route, Func<IBackend, Tensor, Tensor, Tensor?, DType, float[]> run, int hostDequants) in Routes)
                {
                    // A row range takes a bias of the range's length; the other two cover the bias.
                    bool withBias = hostDequants == 0;
                    backend.ResetHostDequantCount();
                    try
                    {
                        AssertFactorApplied(backend, group, io, withBias, run);
                        Assert.Equal(hostDequants, backend.HostDequantCount);
                    }
                    catch (Exception error) when (error is Xunit.Sdk.XunitException)
                    {
                        failures.Add($"{route}, group {group}, {io.Name}: {error.Message}");
                    }
                }
            }
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    /// <summary>Runs <paramref name="run"/> on one weight without and with the factor and compares <c>(damped − bias) / factor</c> with
    /// <c>undamped − bias</c>. A power-of-two factor moves no mantissa bits, so only the bias addition rounds.</summary>
    private static void AssertFactorApplied(IBackend backend, int group, DType io, bool withBias,
        Func<IBackend, Tensor, Tensor, Tensor?, DType, float[]> run)
    {
        using Tensor values = LongCatTestData.Random(new TensorShape(Rows, Columns), 3, 0.05f);
        (Tensor plain, Tensor scale) = Int8ConvRotCodec.QuantizeFromF32(values, group);
        (Tensor damped, Tensor dampedScale) = Int8ConvRotCodec.QuantizeFromF32(values, group);
        using (plain) using (scale) using (damped) using (dampedScale)
        {
            plain.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = group };
            damped.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = dampedScale, ConvRotGroupSize = group };
            damped.Fp8ScaleFactor = Factor;
            using Tensor input = Random(new TensorShape(Tokens, Columns), 4, io);
            using Tensor? bias = withBias ? Random(new TensorShape(Rows), 5, io) : null;
            float[] whole = run(backend, input, plain, bias, io);
            float[] small = run(backend, input, damped, bias, io);
            float[]? offsets = bias is null ? null : Values(bias);
            for (int i = 0; i < whole.Length; i++)
            {
                float b = offsets is null ? 0f : offsets[i % Rows];
                whole[i] -= b;
                small[i] = (small[i] - b) / Factor;
            }
            if (backend is CudaBackend) backend.FreeWeights(bias is null ? [plain, damped] : [plain, damped, bias]);
            double rel = LongCatTestData.RelRms(small, whole);
            Assert.True(rel <= 2e-2, $"the output carries the wrong scale: relative RMS {rel:E2} after undoing the factor");
        }
    }

    private static float[] Single(IBackend backend, Tensor input, Tensor weight, Tensor? bias, DType io)
    {
        using Tensor result = new(new TensorShape(Tokens, Rows), io);
        backend.Linear(result, input, weight, bias);
        return Values(result);
    }

    private static float[] Grouped(IBackend backend, Tensor input, Tensor weight, Tensor? bias, DType io)
    {
        (Tensor other, Tensor scale) = (new Tensor(weight.Shape, DType.I8), weight.QuantInfo!.RowScale!);
        using (other)
        {
            weight.AsReadOnlySpan<byte>().CopyTo(other.AsSpan<byte>());
            other.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = weight.QuantInfo.ConvRotGroupSize };
            using Tensor first = new(new TensorShape(Tokens, Rows), io);
            using Tensor second = new(new TensorShape(Tokens, Rows), io);
            backend.LinearMulti(input, [new LinearOp(first, other, bias), new LinearOp(second, weight, bias)]);
            float[] result = Values(second);
            backend.FreeWeights([other]);
            return result;
        }
    }

    /// <summary>126 rows: the IMMA chain needs a multiple of four.</summary>
    private static float[] RefusedRange(IBackend backend, Tensor input, Tensor weight, Tensor? bias, DType io)
    {
        using Tensor result = new(new TensorShape(Tokens, Rows - 2), io);
        backend.LinearWeightRows(result, input, weight, bias, 0, Rows - 2);
        return Values(result);
    }

    private static Tensor Random(TensorShape shape, int seed, DType dtype)
    {
        Tensor values = LongCatTestData.Random(shape, seed, 1f);
        if (dtype == DType.F32) return values;
        using (values) return values.CastTo(dtype);
    }

    private static float[] Values(Tensor tensor)
    {
        if (tensor.DType == DType.F32) return tensor.AsReadOnlySpan<float>().ToArray();
        using Tensor wide = tensor.CastTo(DType.F32);
        return wide.AsReadOnlySpan<float>().ToArray();
    }
}
