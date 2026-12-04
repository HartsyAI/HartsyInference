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

    // (name, batch, inCh, h, w, outCh, k, stride, pad, bias)
    public static IEnumerable<object[]> Shapes() =>
    [
        ["small 3x3", 1, 16, 24, 24, 32, 3, 1, 1, true],
        ["depthpro2 S head 3x3 256 @144x256", 1, 256, 144, 256, 256, 3, 1, 1, false],
        ["depthpro2 head 3x3 256->128 @288x512", 1, 256, 288, 512, 128, 3, 1, 1, true],
        ["depthpro2 reassemble 3x3 s2", 1, 1024, 36, 64, 1024, 3, 2, 1, true],
        ["vae 3x3 512 @64x64", 1, 512, 64, 64, 512, 3, 1, 1, true],
        ["vae 3x3 256 @128x128", 1, 256, 128, 128, 256, 3, 1, 1, true],
        ["vae 3x3 128 @256x256", 1, 128, 256, 256, 128, 3, 1, 1, true],
        ["vae in 3x3 4->512 @64x64", 1, 4, 64, 64, 512, 3, 1, 1, true],
        ["vae out 3x3 128->3 @256x256", 1, 128, 256, 256, 3, 3, 1, 1, true],
        ["5x5 odd", 2, 24, 33, 47, 40, 5, 1, 2, true],
    ];

    [Theory]
    [MemberData(nameof(Shapes))]
    public void CudnnRoute_MatchesIm2colRoute(string name, int batch, int inCh, int h, int w, int outCh, int k, int stride, int pad, bool bias)
    {
        if (!CudaContext.IsAvailable()) { _output.WriteLine("SKIPPED: CUDA unavailable"); return; }
        int outH = (h + 2 * pad - k) / stride + 1, outW = (w + 2 * pad - k) / stride + 1;
        Random random = new(11);
        using Tensor input = Random(new TensorShape(batch, inCh, h, w), random, 1f);
        using Tensor weight = Random(new TensorShape(outCh, inCh, k, k), random, 1f / MathF.Sqrt(inCh * k * k));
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
            KnobStore.Set(EngineKnobs.ConvCudnnF32, true);
            try
            {
                using CudaBackend backend = new(0, PtxDir()) { HighPrecisionGemm = exact };
                (float[] values, double ms) = Time(backend);
                return (values, ms, backend.CudnnConvPlanStats, backend.CudnnConvEngaged);
            }
            finally
            {
                KnobStore.Clear(EngineKnobs.ConvCudnnF32);
            }
        }

        (float[], double) Time(CudaBackend backend)
        {
            Tensor output = new(new TensorShape(batch, outCh, outH, outW), DType.F32);
            backend.Conv2D(output, input, weight, bias ? biasTensor : null, stride, stride, pad, pad);   // the first call plans and uploads
            backend.Sync();
            const int runs = 8;
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < runs; i++)
            {
                output.Dispose();
                output = new Tensor(new TensorShape(batch, outCh, outH, outW), DType.F32);
                backend.Conv2D(output, input, weight, bias ? biasTensor : null, stride, stride, pad, pad);
            }

            backend.Sync();
            double ms = clock.Elapsed.TotalMilliseconds / runs;
            float[] values = output.AsReadOnlySpan<float>().ToArray();
            output.Dispose();
            return (values, ms);
        }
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
