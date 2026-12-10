using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Times the query-tiled F32 attention core with each GEMM form forced, per-head (TF32 permitted, the engine default) against
/// strided-batched (always plain F32), over tile heights, so the box places <c>CudaBackend.BatchedMinTileRows</c>; on one backend
/// with device-resident operands, alternating the arms so clock and thermal drift hit both. It asserts nothing about speed.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection("SdpaKnobs")]
public sealed class SdpaTiledStridedBatchedSpeedTests(ITestOutputHelper log)
{
    private const int Rounds = 7;

    /// <summary>Every narrow format refused, so only the tiled rows can take the F32 call.</summary>
    private static readonly AttentionNumerics F32Only = AttentionNumerics.Exact with
    {
        Refused = AttentionFormats.F16 | AttentionFormats.Bf16 | AttentionFormats.Int8 | AttentionFormats.Fp8,
    };

    /// <summary>The tile heights the sweep times, which bracket what <c>TileRows</c> picks for H3 on 12 GB and 24 GB cards.</summary>
    private static readonly int[] Tiles = [16, 32, 64, 128, 256, 512];

    /// <summary>MiniMax-H3-like: 56 heads of 128, a 4,096-row query chunk against 5,120 keys, at every tile height of the sweep.</summary>
    [CudaDeviceFact]
    public void H3LikeShapeTileSweep() => Sweep("h3", 56, 4096, 5120, 128, bias: false);

    /// <summary>The H3-like shape with a per-head key bias, which still accumulates head by head.</summary>
    [CudaDeviceFact]
    public void H3LikeShapeKeyBiasTileSweep() => Sweep("h3 keybias", 56, 4096, 5120, 128, bias: true);

    /// <summary>The H3-like shape with an odd key count, where the per-head calls' TF32-permitted GEMMs can take another kernel.</summary>
    [CudaDeviceFact]
    public void H3LikeShapeOddKeysTileSweep() => Sweep("h3 oddkeys", 56, 4096, 5121, 128, bias: false);

    /// <summary>A small call, where launches are most of the time, with an aligned and an odd key count.</summary>
    [CudaDeviceFact]
    public void SmallShapeTileSweep()
    {
        Sweep("small", 24, 1024, 1024, 64, bias: false);
        Sweep("small oddkeys", 24, 1024, 1023, 64, bias: false);
    }

    private void Sweep(string name, int heads, int sq, int skv, int d, bool bias)
    {
        foreach (int tile in Tiles) Time($"{name} tile{tile}", heads, sq, skv, d, tile, bias);
    }

    private void Time(string name, int heads, int sq, int skv, int d, int tile, bool bias)
    {
        KnobStore.Set(EngineKnobs.SdpaForceTiled, true);
        KnobStore.Set(EngineKnobs.SdpaTile, (int?)tile);
        KnobStore.Set(EngineKnobs.SdpaCudnn, false);
        try
        {
            using CudaBackend backend = GpuDevices.OpenCuda();
            using Tensor q = Resident(backend, new TensorShape(1, heads, sq, d), 1);
            using Tensor k = Resident(backend, new TensorShape(1, heads, skv, d), 2);
            using Tensor v = Resident(backend, new TensorShape(1, heads, skv, d), 3);
            using Tensor? mask = bias ? Resident(backend, new TensorShape(1, heads, 1, skv), 4) : null;
            using Tensor output = new(new TensorShape(1, heads, sq, d), DType.F32);
            float scale = 1f / MathF.Sqrt(d);
            long tiledBefore = backend.SdpaTiledExecutionCount;

            double[] perHead = new double[Rounds], batched = new double[Rounds];
            for (int i = -1; i < Rounds; i++)
            {
                // Round -1 warms both arms; then the arm that goes first alternates.
                bool perHeadFirst = i % 2 == 0;
                double a = Once(backend, perHeadFirst, output, q, k, v, mask, scale);
                double b = Once(backend, !perHeadFirst, output, q, k, v, mask, scale);
                if (i < 0) continue;
                perHead[i] = perHeadFirst ? a : b;
                batched[i] = perHeadFirst ? b : a;
            }
            Assert.Equal(2L * (Rounds + 1), backend.SdpaTiledExecutionCount - tiledBefore);

            double old = Median(perHead), now = Median(batched);
            string rule = CudaBackend.UsesBatchedGemms(Math.Min(tile, sq)) ? "batched" : "per-head";
            log.WriteLine($"{name} ({heads} heads x {d}, {sq} x {skv}): per-head {old:F2} ms, strided-batched {now:F2} ms (median of {Rounds}), "
                + $"speedup {old / now:F2}x, the rule runs {rule}; per-head [{string.Join(", ", perHead.Select(t => t.ToString("F2")))}], "
                + $"strided-batched [{string.Join(", ", batched.Select(t => t.ToString("F2")))}]");
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.SdpaForceTiled);
            KnobStore.Clear(EngineKnobs.SdpaTile);
            KnobStore.Clear(EngineKnobs.SdpaCudnn);
        }
    }

    private static double Once(CudaBackend backend, bool perHead, Tensor output, Tensor q, Tensor k, Tensor v, Tensor? mask, float scale)
    {
        backend.SdpaTiledGemmFormForTest = perHead ? CudaBackend.TiledGemmForm.PerHead : CudaBackend.TiledGemmForm.Batched;
        try
        {
            backend.Sync();
            Stopwatch watch = Stopwatch.StartNew();
            backend.Attention(AttentionCall.FromScaledDotProductAttention(output, q, k, v, mask, scale, false) with { Numerics = F32Only });
            backend.Sync();
            return watch.Elapsed.TotalMilliseconds;
        }
        finally
        {
            backend.SdpaTiledGemmFormForTest = CudaBackend.TiledGemmForm.Auto;
        }
    }

    private static double Median(double[] times)
    {
        double[] sorted = (double[])times.Clone();
        Array.Sort(sorted);
        return sorted[sorted.Length / 2];
    }

    private static Tensor Resident(IBackend backend, TensorShape shape, int seed)
    {
        using Tensor host = new(shape, DType.F32);
        Span<float> values = host.AsSpan<float>();
        Random random = new(seed);
        for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() - 0.5f;
        Tensor resident = new(shape, DType.F32);
        backend.Scale(resident, host, 1f);
        backend.Sync();
        return resident;
    }
}
