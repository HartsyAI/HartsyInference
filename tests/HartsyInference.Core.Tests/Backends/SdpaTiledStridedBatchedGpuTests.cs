using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The query-tiled F32 attention core's strided-batched QKᵀ and PV launches against the per-head <c>cublasGemmEx</c> loops they
/// replaced, on one backend through <see cref="CudaBackend.SdpaTiledPerHeadGemmsForTest"/>, at a pinned tile height so both arms run the
/// same tiles. Each case checks that the same row ran in both arms and the tiled core ran once, that the score tile is the same size,
/// and that the outputs agree within <see cref="MaxRelativeL2"/> and <see cref="MaxAbsDiff"/>.</summary>
/// <remarks>The bound is fixed in advance, before any GPU run: each head is the same GEMM in both arms, but cuBLAS may choose a different
/// kernel (tile shape, split-K) for a batched launch than for a single one, which changes the summation order of the K-dimension dot
/// products by rounding only. Every case prints whether the arms were bit-identical, so the first GPU run records the real figure.</remarks>
[Trait("Category", "GpuIntegration")]
[Collection("SdpaKnobs")]
public sealed class SdpaTiledStridedBatchedGpuTests(ITestOutputHelper log)
{
    /// <summary>Relative L2 of the strided-batched output against the per-head output.</summary>
    private const double MaxRelativeL2 = 1e-6;

    /// <summary>Largest element difference allowed; the outputs are averages of values in [-0.5, 0.5).</summary>
    private const double MaxAbsDiff = 1e-5;

    /// <summary>Every narrow format refused, so no INT8, Sage, flash F16 or cuDNN row can take the F32 call before the tiled rows.</summary>
    private static readonly AttentionNumerics F32Only = AttentionNumerics.Exact with
    {
        Refused = AttentionFormats.F16 | AttentionFormats.Bf16 | AttentionFormats.Int8 | AttentionFormats.Fp8,
    };

    /// <summary>A MiniMax-H3-like call: 56 heads of 128, a 4,096-row query chunk against 5,120 keys, unbiased and with a per-head key bias,
    /// in TF32 and in plain F32. About 680 MB of device memory per call at the 128-row tile: Q and the output 117 MB each, K and V
    /// 147 MB each, the score tile 147 MB.</summary>
    [CudaDeviceFact]
    public void H3LikeShapeAgreesWithThePerHeadLoop() => CompareAll(
        new Case("h3", 1, 56, 4096, 5120, 128, Tile: 128, BiasKind.None, Reference: false),
        new Case("h3.keybias", 1, 56, 4096, 5120, 128, Tile: 128, BiasKind.PerHead, Reference: false));

    /// <summary>A small call, a tile of one query row (the most launches per call), a tile that does not divide the query rows, a tile
    /// that leaves one short last tile, and a tile clamped to the whole call.</summary>
    [CudaDeviceFact]
    public void SmallShapesAndTileBoundariesAgreeWithThePerHeadLoop() => CompareAll(
        new Case("small", 1, 2, 64, 96, 32, Tile: 16, BiasKind.None),
        new Case("tile1", 1, 3, 37, 101, 64, Tile: 1, BiasKind.None),
        new Case("tile37", 1, 3, 1537, 1537, 64, Tile: 37, BiasKind.None),
        new Case("tile512.keybias", 1, 3, 1537, 777, 64, Tile: 512, BiasKind.PerHead),
        new Case("tile.whole", 1, 4, 300, 300, 64, Tile: 100000, BiasKind.Shared));

    /// <summary>Batch and head counts whose product is odd and prime-factored unevenly (2×7, 3×5), a head dim that is not a power of two,
    /// and a per-batch key bias, whose rows sit at the batch stride rather than at one stride per head.</summary>
    [CudaDeviceFact]
    public void UnevenBatchAndHeadCountsAgreeWithThePerHeadLoop() => CompareAll(
        new Case("b2h7.perbatch", 2, 7, 129, 257, 72, Tile: 50, BiasKind.PerBatch),
        new Case("b3h5", 3, 5, 200, 333, 80, Tile: 64, BiasKind.None));

    /// <summary>The BF16 materialized row runs the same core on its F32 casts when tiling is forced (S.11).</summary>
    [CudaDeviceFact]
    public void Bf16CastCallAgreesWithThePerHeadLoop() =>
        CompareAll(new Case("bf16.cast", 1, 4, 513, 640, 64, Tile: 100, BiasKind.None, Reference: false, DTypeOverride: DType.BF16));

    /// <summary>A throw between one tile's QKᵀ and its softmax, after earlier tiles completed, releases the score tile, the bias ones
    /// vector and the uploaded operands: once settled, the pool's handed-out bytes and the activation cache are back where they were, and
    /// the next call on the backend gives the bits a clean call gave.</summary>
    [CudaDeviceFact]
    public void ThrowMidLoopReleasesEveryScratchBuffer()
    {
        Case shape = new("throw", 1, 3, 400, 300, 64, Tile: 64, BiasKind.PerHead);
        using KnobPins _ = new(shape.Tile);
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Operands ops = Operands.Make(shape);
        float[] clean = Run(backend, ops, shape, perHead: false).Values;
        DeviceMemoryUsage before = Settled(backend);
        Assert.True(before.PoolUsedBytes >= 0 && before.ActivationBytes >= 0, $"the allocator figures are unavailable: {before.Describe()}");

        backend.SdpaTiledTileProbeForTest = q0 =>
        {
            if (q0 >= 2L * shape.Tile) throw new InjectedTileFault();
        };
        try
        {
            Assert.Throws<InjectedTileFault>(() => Run(backend, ops, shape, perHead: false));
        }
        finally
        {
            backend.SdpaTiledTileProbeForTest = null;
        }

        DeviceMemoryUsage after = Settled(backend);
        Assert.True(after.PoolUsedBytes == before.PoolUsedBytes && after.ActivationBytes == before.ActivationBytes,
            $"pool used {before.PoolUsedBytes} -> {after.PoolUsedBytes} bytes, activations {before.ActivationBytes} -> {after.ActivationBytes} bytes");
        float[] again = Run(backend, ops, shape, perHead: false).Values;
        Assert.True(clean.AsSpan().SequenceEqual(again), "the call after the fault differs from the clean call");
    }

    /// <summary>Runs every case in TF32 and in plain F32 and reports them all before failing, so one GPU run records every figure.</summary>
    private void CompareAll(params Case[] cases)
    {
        List<string> failures = [];
        foreach (bool exact in (bool[])[false, true])
        {
            foreach (Case shape in cases)
            {
                if (shape.Type != DType.F32 && exact) continue;
                try
                {
                    if (Compare(shape, exact) is { } failure) failures.Add(failure);
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    failures.Add($"{shape.Name}: {error.GetType().Name}: {error.Message}");
                }
            }
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    /// <summary>One case on one backend: null when every check holds, else what failed. Both arms are also measured against the host
    /// reference where it is cheap, so a run can tell a summation reorder (both arms equally close) from a precision change (one arm
    /// near TF32's 1e-3, the other far closer).</summary>
    private string? Compare(Case shape, bool exact)
    {
        using KnobPins _ = new(shape.Tile);
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = exact;
        using Operands ops = Operands.Make(shape);

        Arm old = Run(backend, ops, shape, perHead: true);
        Arm batched = Run(backend, ops, shape, perHead: false);
        string label = $"{shape.Name} {(exact ? "F32" : "TF32")}";
        (double relL2, double maxAbs, bool identical) = Diff(old.Values, batched.Values);
        string referenceText = "";
        if (shape.Reference)
        {
            float[] reference = HostReference(ops);
            referenceText = $", against the host reference: per-head {Diff(reference, old.Values).RelL2:E3}, "
                + $"strided-batched {Diff(reference, batched.Values).RelL2:E3}";
        }
        log.WriteLine($"{label}: bit-identical {identical}, relative L2 {relL2:E3}, max abs {maxAbs:E3}, rows {old.Row}/{batched.Row}, "
            + $"tiled calls {old.TiledCalls}/{batched.TiledCalls}, score tile {old.ScoreTileBytes}/{batched.ScoreTileBytes} bytes{referenceText}");

        List<string> wrong = [];
        if (old.TiledCalls != 1 || batched.TiledCalls != 1) wrong.Add($"tiled core ran {old.TiledCalls}/{batched.TiledCalls} times, not once");
        if (old.Row != shape.ExpectedRow || batched.Row != shape.ExpectedRow)
            wrong.Add($"rows {old.Row}/{batched.Row}, expected {shape.ExpectedRow}");
        // The scratch the core allocates is unchanged: the score tile, totalHeads · Br · Skv F32 elements, plus Br ones for a bias.
        long tileBytes = (long)shape.B * shape.H * Math.Min(shape.Tile, shape.Sq) * shape.Skv * sizeof(float);
        if (old.ScoreTileBytes != tileBytes || batched.ScoreTileBytes != tileBytes)
            wrong.Add($"score tile {old.ScoreTileBytes}/{batched.ScoreTileBytes} bytes, expected {tileBytes}");
        if (relL2 > MaxRelativeL2 || maxAbs > MaxAbsDiff) wrong.Add($"relative L2 {relL2:E3}, max abs {maxAbs:E3}");
        return wrong.Count == 0 ? null : $"{label}: {string.Join("; ", wrong)}";
    }

    private static float[] HostReference(Operands ops)
    {
        using Tensor expected = new(ops.Query.Shape, DType.F32);
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(expected, ops.Query, ops.Key, ops.Value, ops.Bias, ops.Scale, false);
        AttentionHostReference.Run(in call);
        return expected.AsReadOnlySpan<float>().ToArray();
    }

    private static Arm Run(CudaBackend backend, Operands ops, Case shape, bool perHead)
    {
        backend.SdpaTiledPerHeadGemmsForTest = perHead;
        using Tensor output = new(ops.Query.Shape, ops.Query.DType);
        AttentionNumerics numerics = shape.Type == DType.F32 ? F32Only : F32Only with { Refused = F32Only.Refused & ~AttentionFormats.Bf16 };
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(output, ops.Query, ops.Key, ops.Value, ops.Bias, ops.Scale, false)
            with { Numerics = numerics };
        long tiledBefore = backend.SdpaTiledExecutionCount;
        AttentionRowSnapshot rows;
        AttentionEvidenceEvent[] events;
        using (AttentionEvidenceSession evidence = AttentionEvidence.Begin(256))
        {
            AttentionRowTally.Begin();
            try
            {
                backend.Attention(in call);
                backend.Sync();
            }
            finally
            {
                rows = AttentionRowTally.End();
                backend.SdpaTiledPerHeadGemmsForTest = false;
            }
            events = evidence.Snapshot();
        }

        backend.OffloadActivation(output);
        long scoreTile = events.Where(e => e.Kind == AttentionEvidenceKind.Workspace && e.Site == "cuda.tiled.scores").Sum(e => e.Bytes);
        return new Arm(ToFloats(output), rows.Id0, backend.SdpaTiledExecutionCount - tiledBefore, scoreTile);
    }

    private static float[] ToFloats(Tensor t)
    {
        if (t.DType == DType.F32) return t.AsReadOnlySpan<float>().ToArray();
        ReadOnlySpan<ushort> bits = t.AsReadOnlySpan<ushort>();
        float[] values = new float[bits.Length];
        for (int i = 0; i < bits.Length; i++) values[i] = BitConverter.Int32BitsToSingle(bits[i] << 16);
        return values;
    }

    private static (double RelL2, double MaxAbs, bool Identical) Diff(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double err = 0, norm = 0, maxAbs = 0;
        bool identical = true;
        for (int i = 0; i < reference.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(reference[i]) != BitConverter.SingleToInt32Bits(actual[i])) identical = false;
            double d = (double)actual[i] - reference[i];
            err += d * d;
            norm += (double)reference[i] * reference[i];
            maxAbs = Math.Max(maxAbs, Math.Abs(d));
        }
        return (norm > 0 ? Math.Sqrt(err / norm) : Math.Sqrt(err), maxAbs, identical);
    }

    private static DeviceMemoryUsage Settled(IBackend cuda)
    {
        cuda.Sync();
        Tensor.DrainPendingFinalizerGpuCleanup();
        cuda.Sync();
        cuda.TrimMemoryPool();
        return cuda.GetDeviceMemoryUsage();
    }

    internal enum BiasKind { None, Shared, PerHead, PerBatch }

    /// <summary>One shape; <paramref name="Reference"/> also runs the host reference (too slow at the H3-like shape).</summary>
    internal sealed record Case(string Name, int B, int H, int Sq, int Skv, int D, int Tile, BiasKind Mask, bool Reference = true,
        DType? DTypeOverride = null)
    {
        public DType Type => DTypeOverride ?? DType.F32;

        public string ExpectedRow => Type != DType.F32 ? "materialized" : Mask == BiasKind.None ? "tiled.f32" : "tiled.f32.keybias";
    }

    private sealed record Arm(float[] Values, string? Row, long TiledCalls, long ScoreTileBytes);

    /// <summary>Forces the tiled rows and pins the tile height, and turns cuDNN attention off for the backends opened under it.</summary>
    internal sealed class KnobPins : IDisposable
    {
        public KnobPins(int tile)
        {
            KnobStore.Set(EngineKnobs.SdpaForceTiled, true);
            KnobStore.Set(EngineKnobs.SdpaTile, (int?)tile);
            KnobStore.Set(EngineKnobs.SdpaCudnn, false);
        }

        public void Dispose()
        {
            KnobStore.Clear(EngineKnobs.SdpaForceTiled);
            KnobStore.Clear(EngineKnobs.SdpaTile);
            KnobStore.Clear(EngineKnobs.SdpaCudnn);
        }
    }

    /// <summary>Host operands for one case, seeded so both arms and every run read the same values.</summary>
    internal sealed class Operands : IDisposable
    {
        public required Tensor Query { get; init; }
        public required Tensor Key { get; init; }
        public required Tensor Value { get; init; }
        public Tensor? Bias { get; init; }
        public float Scale { get; init; }

        public static Operands Make(Case c)
        {
            Random rng = new(c.Name.Length * 7919 + c.Sq);
            TensorShape bias = c.Mask switch
            {
                BiasKind.Shared => new TensorShape(1, 1, 1, c.Skv),
                BiasKind.PerHead => new TensorShape(1, c.H, 1, c.Skv),
                BiasKind.PerBatch => new TensorShape(c.B, 1, 1, c.Skv),
                _ => default,
            };
            return new Operands
            {
                Query = Random(rng, new TensorShape(c.B, c.H, c.Sq, c.D), c.Type),
                Key = Random(rng, new TensorShape(c.B, c.H, c.Skv, c.D), c.Type),
                Value = Random(rng, new TensorShape(c.B, c.H, c.Skv, c.D), c.Type),
                Bias = c.Mask == BiasKind.None ? null : KeyBias(rng, bias),
                Scale = 1f / MathF.Sqrt(c.D),
            };
        }

        public void Dispose()
        {
            Query.Dispose();
            Key.Dispose();
            Value.Dispose();
            Bias?.Dispose();
        }

        private static Tensor Random(Random rng, TensorShape shape, DType type)
        {
            Tensor t = new(shape, type);
            if (type == DType.F32)
            {
                Span<float> values = t.AsSpan<float>();
                for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
            }
            else
            {
                Span<ushort> values = t.AsSpan<ushort>();
                for (int i = 0; i < values.Length; i++)
                    values[i] = TensorCasts.F32ToBf16Bits((float)(rng.NextDouble() - 0.5));
            }
            return t;
        }

        /// <summary>A small random bias with every seventh key masked by a large negative, as a padding mask is.</summary>
        private static Tensor KeyBias(Random rng, TensorShape shape)
        {
            Tensor t = new(shape, DType.F32);
            Span<float> values = t.AsSpan<float>();
            long skv = shape[3];
            for (int i = 0; i < values.Length; i++)
                values[i] = i % skv % 7 == 3 ? -1e4f : (float)(rng.NextDouble() - 0.5);
            return t;
        }
    }

    private sealed class InjectedTileFault : Exception;
}
