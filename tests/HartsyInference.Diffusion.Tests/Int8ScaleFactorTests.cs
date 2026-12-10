using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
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

    /// <summary>A BF16 weight with a factor, at one row and at many: the fused GEMV a decode-sized batch takes has no scale input.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ADenseWeightKeepsTheFactorAtEveryBatchSize()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        foreach (int tokens in new[] { 1, Tokens })
        {
            using Tensor input = Random(new TensorShape(tokens, Columns), 4, DType.F32), bias = Random(new TensorShape(Rows), 5, DType.F32);
            (Tensor plain, _) = DenseWeight();
            (Tensor damped, _) = DenseWeight();
            using (plain) using (damped)
            using (Tensor whole = new(new TensorShape(tokens, Rows), DType.F32)) using (Tensor small = new(whole.Shape, DType.F32))
            {
                damped.DampOutput(Factor);
                backend.Linear(whole, input, plain, bias);
                backend.Linear(small, input, damped, bias);
                float[] offsets = Values(bias);
                float[] actual = [.. Values(small).Select((v, i) => (v - offsets[i % Rows]) / Factor)], expected = [.. Values(whole).Select((v, i) => v - offsets[i % Rows])];
                Assert.InRange(LongCatTestData.RelRms(actual, expected), 0, 2e-2);
                backend.FreeWeights([plain, damped, bias]);
            }
        }
    }

    /// <summary>A weight split by hand keeps both parts of its scale: the quantization's and the damp.</summary>
    [Fact]
    public void ASplitWeightKeepsItsDamp()
    {
        using Tensor fused = new(new TensorShape(12, 4), DType.BF16);
        fused.AsSpan<byte>().Clear();
        fused.Fp8ScaleFactor = 0.5f;
        fused.DampOutput(Factor);
        (Tensor q, Tensor k, Tensor v) = ZImageBlock.SplitQkv(fused, 4);
        foreach (Tensor part in new[] { q, k, v })
        {
            using (part) Assert.Equal((0.5f * Factor, Factor), (part.Fp8ScaleFactor, part.OutputDamp));
        }
    }

    /// <summary>A LoRA that rides beside its base weight is damped with it, on an int8 and on a dense weight, and at a decode-sized batch,
    /// which takes another kernel. A scale that undoes a quantization is not a damp: the delta keeps its full strength.</summary>
    [Fact]
    public void TheCpuBackendDampsTheAdjunctWithItsBase()
    {
        using CpuBackend backend = new();
        // Int8 only: the CPU kernel applies no factor to a dense weight (docs/Checklists/ROADMAP.md).
        Assert.Empty(AdjunctFailures(backend, [DType.F32], [0], dense: false));
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaDampsTheAdjunctWithItsBase()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Assert.Empty(AdjunctFailures(backend, [DType.F32, DType.F16], [0, 64], dense: true));
    }

    private static List<string> AdjunctFailures(IBackend backend, DType[] ios, int[] groups, bool dense)
    {
        List<string> failures = [];
        foreach (DType io in ios)
        {
            foreach (int tokens in new[] { 1, Tokens })
            {
                foreach (int group in groups) Check($"int8 group {group}", () => Int8Weight(group));
                if (dense) Check("dense BF16", DenseWeight);

                void Check(string name, Func<(Tensor, Tensor?)> make)
                {
                    float[] whole = WithAdjunct(backend, make, tokens, io, _ => { });
                    float[] damped = WithAdjunct(backend, make, tokens, io, weight => weight.DampOutput(Factor));
                    for (int i = 0; i < damped.Length; i++) damped[i] /= Factor;
                    double rel = LongCatTestData.RelRms(damped, whole);
                    if (rel > 2e-2) failures.Add($"{name}, {tokens} tokens, {io.Name}: relative RMS {rel:E2} after undoing the damp");
                    // Half the bytes' scale is half the base product and the whole delta.
                    float[] baseOnly = WithAdjunct(backend, make, tokens, io, _ => { }, strength: 0f);
                    float[] rescaled = WithAdjunct(backend, make, tokens, io, weight => weight.Fp8ScaleFactor = 0.5f);
                    float[] expected = new float[whole.Length];
                    for (int i = 0; i < expected.Length; i++) expected[i] = whole[i] - 0.5f * baseOnly[i];
                    rel = LongCatTestData.RelRms(rescaled, expected);
                    if (rel > 2e-2) failures.Add($"{name}, {tokens} tokens, {io.Name}: relative RMS {rel:E2} with a quantization scale of 0.5");
                }
            }
        }
        return failures;
    }

    private static (Tensor Weight, Tensor? Scale) Int8Weight(int group)
    {
        using Tensor values = LongCatTestData.Random(new TensorShape(Rows, Columns), 3, 0.05f);
        (Tensor weight, Tensor scale) = Int8ConvRotCodec.QuantizeFromF32(values, group);
        weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale, ConvRotGroupSize = group };
        return (weight, scale);
    }

    private static (Tensor Weight, Tensor? Scale) DenseWeight()
    {
        using Tensor values = LongCatTestData.Random(new TensorShape(Rows, Columns), 3, 0.05f);
        return (values.CastTo(DType.BF16), null);
    }

    /// <summary>One product with a rank-4 adjunct about as large as the base product, so either part at a wrong scale shows.</summary>
    private static float[] WithAdjunct(IBackend backend, Func<(Tensor, Tensor?)> make, int tokens, DType io, Action<Tensor> scaleWeight, float strength = 1f)
    {
        (Tensor bare, Tensor? scale) = make();
        using Tensor down = LongCatTestData.Random(new TensorShape(4, Columns), 6, 0.05f);
        using Tensor up = LongCatTestData.Random(new TensorShape(Rows, 4), 7, 0.5f);
        using (bare) using (scale)
        using (Tensor weight = bare.WithLowRankAdjunct(new LowRankAdjunct { Terms = [new LowRankAdjunctTerm { Down = down, Up = up, Scale = strength }] }))
        {
            scaleWeight(weight);
            using Tensor input = Random(new TensorShape(tokens, Columns), 4, io);
            using Tensor result = new(new TensorShape(tokens, Rows), io);
            backend.Linear(result, input, weight, null);
            float[] values = Values(result);
            if (backend is CudaBackend) backend.FreeWeights([weight, down, up]);
            return values;
        }
    }

    /// <summary>Runs <paramref name="run"/> on one weight without and with the factor and compares <c>(damped − bias) / factor</c> with
    /// <c>undamped − bias</c>. A power-of-two factor moves no mantissa bits, so only the bias addition rounds.</summary>
    private static void AssertFactorApplied(IBackend backend, int group, DType io, bool withBias,
        Func<IBackend, Tensor, Tensor, Tensor?, DType, float[]> run)
    {
        (Tensor plain, Tensor? scale) = Int8Weight(group);
        (Tensor damped, Tensor? dampedScale) = Int8Weight(group);
        using (plain) using (scale) using (damped) using (dampedScale)
        {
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
