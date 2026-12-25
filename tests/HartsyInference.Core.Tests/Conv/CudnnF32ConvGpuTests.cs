using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>
/// The F32 cuDNN convolution route (<c>numerics.convCudnnF32</c>) against the im2col + cuBLAS route it replaces, on the shapes of Depth Pro 2's head and of VAE-like
/// decoders: the exact lane (<see cref="IBackend.HighPrecisionGemm"/>, no TF32 on either side) must agree to F32 rounding, the default lane (TF32 wherever the GEMM
/// would use it) to TF32 rounding; each case prints both routes' warm times, the largest relative difference and the plan-build cost of the cuDNN route.
/// </summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudnnF32ConvGpuTests
{
    private readonly ITestOutputHelper _output;

    public CudnnF32ConvGpuTests(ITestOutputHelper output) => _output = output;

    /// <summary>A pointwise identity must preserve every F32 mantissa after the ordinary length bucket is warm.</summary>
    [Fact]
    public void PointwiseProjection_KeepsExactAndDefaultPlansSeparate()
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        const int channels = 128;
        using CudaBackend backend = new(0, PtxDir());
        using Tensor input = Random(new TensorShape(1, channels, 128), new Random(19), 1f);
        using Tensor weight = new(new TensorShape(channels, channels, 1), DType.F32);
        Span<float> matrix = weight.AsSpan<float>();
        matrix.Clear();
        for (int i = 0; i < channels; i++) matrix[i * channels + i] = 1f;
        float[] reference = input.AsReadOnlySpan<float>().ToArray();

        float[] Run()
        {
            using Tensor output = new(input.Shape, DType.F32);
            backend.Conv1d(output, input, weight, null, 1, 0, 0, 1, 1);
            return output.AsReadOnlySpan<float>().ToArray();
        }

        float[] normal = Run();
        Assert.True(backend.CudnnConvEngaged);
        CudnnConvPlanStats before = backend.CudnnConvPlanStats;
        using (new F32ProjectionScope(backend))
        {
            Assert.Equal(reference, Run());
            Assert.Equal(reference, Run());
        }
        CudnnConvPlanStats after = backend.CudnnConvPlanStats;
        Assert.Equal(before.PlanBuilds + 1, after.PlanBuilds);
        Assert.Equal(before.BucketPlanBuilds, after.BucketPlanBuilds);
        Assert.Equal(normal, Run());
        Assert.Equal(after.PlanBuilds, backend.CudnnConvPlanStats.PlanBuilds);
        Assert.False(backend.CudnnConvDead);
    }

    // (name, batch, inCh, h, w, outCh, kH, kW, strideH, strideW, padH, padW, bias)
    public static IEnumerable<object[]> Shapes() =>
    [
        ["small 3x3", 1, 16, 24, 24, 32, 3, 3, 1, 1, 1, 1, true],
        ["depthpro2 S head 3x3 256 @144x256", 1, 256, 144, 256, 256, 3, 3, 1, 1, 1, 1, false],
        ["depthpro2 head 3x3 256->128 @288x512", 1, 256, 288, 512, 128, 3, 3, 1, 1, 1, 1, true],
        ["depthpro2 reassemble 3x3 s2", 1, 1024, 36, 64, 1024, 3, 3, 2, 2, 1, 1, true],
        ["vae 3x3 512 @64x64", 1, 512, 64, 64, 512, 3, 3, 1, 1, 1, 1, true],
        ["vae 3x3 256 @128x128", 1, 256, 128, 128, 256, 3, 3, 1, 1, 1, 1, true],
        ["vae 3x3 128 @256x256", 1, 128, 256, 256, 128, 3, 3, 1, 1, 1, 1, true],
        ["vae in 3x3 4->512 @64x64", 1, 4, 64, 64, 512, 3, 3, 1, 1, 1, 1, true],
        ["vae out 3x3 128->3 @256x256", 1, 128, 256, 256, 3, 3, 3, 1, 1, 1, 1, true],
        ["5x5 odd", 2, 24, 33, 47, 40, 5, 5, 1, 1, 2, 2, true],
        // H and W differ everywhere below, so a swapped H/W anywhere in the route would change the result.
        ["1x7 kernel", 1, 32, 40, 56, 48, 1, 7, 1, 1, 0, 3, true],
        ["7x1 kernel", 1, 32, 40, 56, 48, 7, 1, 1, 1, 3, 0, true],
        ["7x7 kernel", 1, 16, 45, 61, 24, 7, 7, 1, 1, 3, 3, true],
        ["stride 2x1", 1, 32, 48, 40, 32, 3, 3, 2, 1, 1, 1, true],
        ["stride 1x2", 1, 32, 40, 48, 32, 3, 3, 1, 2, 1, 1, true],
        ["pad 1x2 on 3x5", 1, 24, 37, 29, 40, 3, 5, 1, 1, 1, 2, true],
        ["pad 2x0 on 5x3", 1, 24, 37, 29, 40, 5, 3, 1, 1, 2, 0, true],
    ];

    [Theory]
    [MemberData(nameof(Shapes))]
    public void CudnnRoute_MatchesIm2colRoute(string name, int batch, int inCh, int h, int w, int outCh, int kH, int kW, int strideH, int strideW, int padH, int padW, bool bias)
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        int outH = (h + 2 * padH - kH) / strideH + 1, outW = (w + 2 * padW - kW) / strideW + 1;
        Random random = new(11);
        using Tensor input = Random(new TensorShape(batch, inCh, h, w), random, 1f);
        using Tensor weight = Random(new TensorShape(outCh, inCh, kH, kW), random, 1f / MathF.Sqrt(inCh * kH * kW));
        using Tensor biasTensor = Random(new TensorShape(outCh), random, 0.1f);

        foreach (bool exact in new[] { true, false })
        {
            (float[] old, double oldMs) = Run(cudnn: false, exact);
            (float[] fresh, double newMs, CudnnConvPlanStats stats, bool engaged) = RunCudnn(exact);
            double maxAbs = 0, maxRel = 0, refMax = old.Max(Math.Abs);
            double sumSq = 0, refSq = 0;
            for (int i = 0; i < old.Length; i++)
            {
                double d = Math.Abs(fresh[i] - old[i]);
                maxAbs = Math.Max(maxAbs, d);
                maxRel = Math.Max(maxRel, d / Math.Max(Math.Abs(old[i]), 1e-3 * refMax));
                sumSq += d * d;
                refSq += (double)old[i] * old[i];
            }

            double relRms = Math.Sqrt(sumSq / Math.Max(refSq, 1e-30));
            _output.WriteLine($"CONV {name} {(exact ? "exact" : "default")}: im2col {oldMs:F2} ms, cudnn {newMs:F2} ms ({(engaged ? "engaged" : "NOT engaged")}), relRMS {relRms:E2}, "
                + $"max abs {maxAbs:E2}, max rel (floor 1e-3 of peak) {maxRel:E2}; plan build {stats.BuildMs:F1} ms over {stats.PlanBuilds} plan(s)");
            Assert.True(engaged, $"{name}: the cuDNN route did not engage");
            Assert.True(relRms <= (exact ? 1e-5 : 5e-3), $"{name} {(exact ? "exact" : "default")}: relRMS {relRms:E2}");
        }

        (float[], double) Run(bool cudnn, bool exact)
        {
            bool? previous = KnobStore.HasOverride(EngineKnobs.ConvCudnnF32) ? EngineKnobs.ConvCudnnF32.Value : null;
            KnobStore.Set(EngineKnobs.ConvCudnnF32, cudnn);
            try
            {
                using CudaBackend backend = new(0, PtxDir()) { HighPrecisionGemm = exact };
                return Time(backend);
            }
            finally
            {
                if (previous is { } p) KnobStore.Set(EngineKnobs.ConvCudnnF32, p);
                else KnobStore.Clear(EngineKnobs.ConvCudnnF32);
            }
        }

        (float[], double, CudnnConvPlanStats, bool) RunCudnn(bool exact)
        {
            bool? previous = KnobStore.HasOverride(EngineKnobs.ConvCudnnF32) ? EngineKnobs.ConvCudnnF32.Value : null;
            KnobStore.Set(EngineKnobs.ConvCudnnF32, true);
            try
            {
                using CudaBackend backend = new(0, PtxDir()) { HighPrecisionGemm = exact };
                (float[] values, double ms) = Time(backend);
                return (values, ms, backend.CudnnConvPlanStats, backend.CudnnConvEngaged);
            }
            finally
            {
                if (previous is { } p) KnobStore.Set(EngineKnobs.ConvCudnnF32, p);
                else KnobStore.Clear(EngineKnobs.ConvCudnnF32);
            }
        }

        (float[], double) Time(CudaBackend backend)
        {
            Tensor output = new(new TensorShape(batch, outCh, outH, outW), DType.F32);
            backend.Conv2D(output, input, weight, bias ? biasTensor : null, strideH, strideW, padH, padW);   // the first call plans and uploads
            backend.Sync();
            const int runs = 8;
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < runs; i++)
            {
                output.Dispose();
                output = new Tensor(new TensorShape(batch, outCh, outH, outW), DType.F32);
                backend.Conv2D(output, input, weight, bias ? biasTensor : null, strideH, strideW, padH, padW);
            }

            backend.Sync();
            double ms = clock.Elapsed.TotalMilliseconds / runs;
            float[] values = output.AsReadOnlySpan<float>().ToArray();
            output.Dispose();
            return (values, ms);
        }
    }

    [Fact]
    public void NoPlan_FallsBackPerShape_WithoutSwitchingOffAnyRoute()
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        Random random = new(5);
        using Tensor input = Random(new TensorShape(1, 16, 24, 24), random, 1f);
        using Tensor weight = Random(new TensorShape(32, 16, 3, 3), random, 0.1f);
        using Tensor reference = new(new TensorShape(1, 32, 24, 24), DType.F32);
        using Tensor actual = new(new TensorShape(1, 32, 24, 24), DType.F32);

        float[] expected;
        bool? previous = KnobStore.HasOverride(EngineKnobs.ConvCudnnF32) ? EngineKnobs.ConvCudnnF32.Value : null;
        KnobStore.Set(EngineKnobs.ConvCudnnF32, false);
        try
        {
            using CudaBackend old = new(0, PtxDir()) { HighPrecisionGemm = true };
            old.Conv2D(reference, input, weight, null, 1, 1, 1, 1);
            old.Sync();
            expected = reference.AsReadOnlySpan<float>().ToArray();   // read back before the backend that holds the device copy goes away
        }
        finally
        {
            if (previous is { } p) KnobStore.Set(EngineKnobs.ConvCudnnF32, p);
            else KnobStore.Clear(EngineKnobs.ConvCudnnF32);
        }

        using CudaBackend backend = new(0, PtxDir()) { HighPrecisionGemm = true };
        int planFailures = 0;
        backend.TestCudnnConvF32PlanFailure = () => { planFailures++; return true; };
        backend.Conv2D(actual, input, weight, null, 1, 1, 1, 1);
        backend.Sync();
        ReadOnlySpan<float> got = actual.AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - got[i]));
        Assert.True(worst == 0, $"the fallback differs from the im2col route by {worst:E2}");
        Assert.Equal(1, planFailures);
        Assert.False(backend.CudnnConvDead, "an F32 planning failure switched the shared cuDNN convolution routes off");
        Assert.False(backend.CudnnConvF32Dead, "a shape without a plan switched the whole F32 route off");

        // The same shape again does not search again; and an F16 convolution on the same backend still takes cuDNN.
        using Tensor again = new(new TensorShape(1, 32, 24, 24), DType.F32);
        backend.Conv2D(again, input, weight, null, 1, 1, 1, 1);
        Assert.Equal(1, planFailures);
        using Tensor input16 = Half16(new TensorShape(1, 16, 24, 24), random, 1f);
        using Tensor weight16 = Half16(new TensorShape(32, 16, 3, 3), random, 0.1f);
        using Tensor output16 = new(new TensorShape(1, 32, 24, 24), DType.F16);
        backend.Conv2D(output16, input16, weight16, null, 1, 1, 1, 1);
        backend.Sync();
        Assert.True(backend.CudnnConvEngaged, "the F16 convolution did not take cuDNN after an F32 planning failure");
        Assert.False(backend.CudnnConvDead);

        // A different F32 shape still gets its cuDNN plan.
        backend.TestCudnnConvF32PlanFailure = null;
        using Tensor other = new(new TensorShape(1, 32, 24, 24), DType.F32);
        using Tensor input2 = Random(new TensorShape(1, 16, 24, 24), random, 1f);
        using Tensor weight2 = Random(new TensorShape(32, 16, 5, 5), random, 0.1f);
        using Tensor other5 = new(new TensorShape(1, 32, 24, 24), DType.F32);
        backend.Conv2D(other5, input2, weight2, null, 1, 1, 2, 2);
        backend.Sync();
        Assert.True(backend.CudnnConvPlanStats.PlanBuilds >= 2, "the second F32 shape did not build a cuDNN plan");
    }

    [Fact]
    public void InsideAGraphCapture_AShapeWithoutAPlanRunsIm2colAndAPlannedShapeStillWorks()
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        Random random = new(9);
        using Tensor inputA = Random(new TensorShape(1, 16, 24, 24), random, 1f);
        using Tensor weightA = Random(new TensorShape(32, 16, 3, 3), random, 0.1f);
        using Tensor inputB = Random(new TensorShape(1, 24, 20, 20), random, 1f);
        using Tensor weightB = Random(new TensorShape(40, 24, 5, 5), random, 0.1f);
        using CudaBackend backend = new(0, PtxDir()) { HighPrecisionGemm = true };

        // Shape A has its plan (built eagerly); shape B's tensors are resident but B has no plan, so a capture must not try to build one.
        using Tensor eagerA = new(new TensorShape(1, 32, 24, 24), DType.F32);
        backend.Conv2D(eagerA, inputA, weightA, null, 1, 1, 1, 1);
        backend.Sync();
        float[] expectedA = eagerA.AsReadOnlySpan<float>().ToArray();
        backend.PreloadWeights([inputB, weightB]);
        long plansBefore = backend.CudnnConvPlanStats.PlanBuilds;

        using Tensor capturedA = new(new TensorShape(1, 32, 24, 24), DType.F32);
        using Tensor capturedB = new(new TensorShape(1, 40, 20, 20), DType.F32);
        object graph = backend.CaptureGraph(() =>
        {
            backend.Conv2D(capturedA, inputA, weightA, null, 1, 1, 1, 1);
            backend.Conv2D(capturedB, inputB, weightB, null, 1, 1, 2, 2);
        })!;
        try
        {
            Assert.Equal(plansBefore, backend.CudnnConvPlanStats.PlanBuilds);
            Assert.False(backend.CudnnConvDead);
            Assert.False(backend.CudnnConvF32Dead);
            backend.LaunchGraph(graph);
            backend.Sync();
            Assert.True(capturedA.AsReadOnlySpan<float>().SequenceEqual(expectedA), "the planned shape's replay differs from its eager result");

            // B's reference: the same convolution eagerly (it builds its plan now, outside the capture).
            using Tensor eagerB = new(new TensorShape(1, 40, 20, 20), DType.F32);
            backend.Conv2D(eagerB, inputB, weightB, null, 1, 1, 2, 2);
            backend.Sync();
            Assert.True(backend.CudnnConvPlanStats.PlanBuilds > plansBefore, "the shape did not get its plan outside the capture");
            ReadOnlySpan<float> want = eagerB.AsReadOnlySpan<float>(), got = capturedB.AsReadOnlySpan<float>();
            double worst = 0, peak = 0;
            for (int i = 0; i < want.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(want[i] - got[i]));
                peak = Math.Max(peak, Math.Abs(want[i]));
            }

            Assert.True(worst <= 1e-5 * peak, $"the im2col replay differs from the cuDNN result by {worst:E2} (peak {peak:E2})");
        }
        finally
        {
            backend.DisposeGraph(graph);
        }
    }

    /// <summary>A 3-D convolution declines its native route when the workspace limit leaves cuDNN only an engine without tensor cores, which is
    /// slower than the caller's 2-D route. The same shape in BF16 needs no workspace, and a smaller F32 one stays within the limit.</summary>
    [Theory]
    [InlineData(true, 832, false)]
    [InlineData(false, 832, true)]
    [InlineData(true, 416, true)]
    public void ALarge3dConvolutionWithoutTensorCoresIsDeclined(bool f32, int width, bool served)
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        DType dtype = f32 ? DType.F32 : DType.BF16;
        using CudaBackend backend = new(0, PtxDir());
        using Tensor frames = Zeros(dtype, 5, 128, 480, width), weight = Zeros(dtype, 64, 128, 3, 3, 3), result = new(new TensorShape([1, 64, 3, 480, width]), dtype);
        Assert.Equal(served, backend.TryConv3DFrameMajor(result, frames, weight, null, 1, 1, 1, 1, 1));
        Assert.Equal(served ? 1 : 0, backend.ChannelsLastConvCount);
    }

    private static Tensor Zeros(DType dtype, params long[] dims)
    {
        Tensor t = new(new TensorShape(dims), dtype);
        t.AsSpan<byte>().Clear();
        return t;
    }

    private static Tensor Half16(TensorShape shape, Random random, float scale)
    {
        Tensor t = new(shape, DType.F16);
        Span<ushort> span = t.AsSpan<ushort>();
        for (int i = 0; i < span.Length; i++) span[i] = BitConverter.HalfToUInt16Bits((Half)((random.NextDouble() * 2 - 1) * scale));
        return t;
    }

    private static Tensor Random(TensorShape shape, Random random, float scale)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = (float)(random.NextDouble() * 2 - 1) * scale;
        return t;
    }

    private static string PtxDir()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate)) return candidate;
        }

        throw new DirectoryNotFoundException("src/HartsyInference.Cuda/Ptx not found above the test output directory.");
    }
}
