using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The CUDA row the LongCat DiT's self-attention call takes, with and without its F16 permission (<c>numerics.longcatAttentionF16</c>): the call
/// LongCatBlock makes (32 heads of 128, head-major F32 operands, no mask) planned and timed at the token counts a clip reaches (2,550 at 480x272x17,
/// 16,320 at 832x480x29, 37,440 at 832x480x93), and the F16 output against the F32 one. <c>LONGCAT_ATTN_TOKENS</c> (comma-separated; default 2,550) sets the counts and
/// <c>LONGCAT_ATTN_REPS</c> the timed calls (default 3).</summary>
[Trait("Category", "GpuIntegration")]
public sealed class LongCatAttentionRouteGpuTests
{
    private const int Heads = 32, HeadDim = 128;
    private readonly ITestOutputHelper _output;

    public LongCatAttentionRouteGpuTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void TheF16PermissionMovesTheSelfAttentionToCudnn()
    {
        int[] counts = (Environment.GetEnvironmentVariable("LONGCAT_ATTN_TOKENS") ?? "2550")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
        using IBackend cuda = GpuDevices.OpenCuda();
        foreach (int tokens in counts)
        {
            (string exactRow, double exactMs, float[] exact) = Run(cuda, tokens, allowF16: false);
            (string f16Row, double f16Ms, float[] narrowed) = Run(cuda, tokens, allowF16: true);
            double relRms = RelRms(narrowed, exact);
            _output.WriteLine($"tokens {tokens}: F32 row {exactRow} {exactMs:F2} ms; F16 row {f16Row} {f16Ms:F2} ms ({exactMs / f16Ms:F1}x); "
                + $"F16 vs F32 relRMS {relRms:E3}");
            Assert.StartsWith("cudnn", f16Row, StringComparison.Ordinal);
            Assert.True(relRms < 5e-3, $"F16 attention at {tokens} tokens is {relRms:E3} from F32");
        }
    }

    private (string Row, double Ms, float[] Output) Run(IBackend cuda, int tokens, bool allowF16)
    {
        AttentionLayer layer = new(new AttentionLayerConfig { Heads = Heads, KvHeads = Heads, HeadDim = HeadDim, ComputeDType = DType.F32, AllowF16 = allowF16 });
        TensorShape shape = new(1, Heads, tokens, HeadDim);
        using Tensor q = Unit(shape, 1), k = Unit(shape, 2), v = Random(shape, 3);
        string row;
        using (Tensor planned = new(shape, DType.F32))
        {
            AttentionCall call = AttentionCall.FromScaledDotProductAttention(planned, q, k, v, null, layer.Config.EffectiveScale, allowF16: false)
                with { Numerics = layer.Config.Numerics };
            row = cuda.PlanAttention(in call).RowId;
        }
        // One warm call (cuDNN builds its plan), then the timed ones.
        layer.AttendHeadMajorOperands(cuda, q, k, v, default, OperandOwnership.None).Dispose();
        cuda.Sync();
        int reps = int.TryParse(Environment.GetEnvironmentVariable("LONGCAT_ATTN_REPS"), out int r) ? r : 3;
        Stopwatch watch = Stopwatch.StartNew();
        Tensor? last = null;
        for (int i = 0; i < reps; i++)
        {
            last?.Dispose();
            last = layer.AttendHeadMajorOperands(cuda, q, k, v, default, OperandOwnership.None);
        }
        cuda.Sync();
        double ms = watch.Elapsed.TotalMilliseconds / reps;
        using (last)
            return (row, ms, last!.AsReadOnlySpan<float>().ToArray());
    }

    /// <summary>Each head row normalised to unit RMS times a per-channel weight near one, as the block's QK RMS norm leaves Q and K.</summary>
    private static Tensor Unit(TensorShape shape, int seed)
    {
        Tensor t = Random(shape, seed);
        Span<float> s = t.AsSpan<float>();
        for (int row = 0; row < s.Length; row += HeadDim)
        {
            Span<float> r = s.Slice(row, HeadDim);
            double sum = 0;
            foreach (float x in r) sum += x * x;
            float inv = (float)(1.0 / Math.Sqrt(sum / HeadDim + 1e-6));
            for (int i = 0; i < r.Length; i++) r[i] *= inv * (1f + 0.5f * (i % 7) / 7f);
        }
        return t;
    }

    private static Tensor Random(TensorShape shape, int seed)
    {
        Tensor t = new(shape, DType.F32);
        Random rng = new(seed);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2 - 1);
        return t;
    }

    private static double RelRms(float[] a, float[] b)
    {
        double diff = 0, refSum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            diff += d * d;
            refSum += (double)b[i] * b[i];
        }
        return Math.Sqrt(diff / Math.Max(refSum, 1e-30));
    }
}
