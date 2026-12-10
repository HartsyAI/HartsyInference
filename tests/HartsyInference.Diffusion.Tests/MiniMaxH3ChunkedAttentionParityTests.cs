using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The chunked attention of the MiniMax-H3 DiT goes through the transformer's <see cref="AttentionLayer"/>, as the dense
/// attention does, so the layer's numerics, refusals and profiler scope reach long sequences too; and that route computes the
/// same thing the direct <see cref="IBackend.ScaledDotProductAttention"/> call it replaced did.</summary>
/// <remarks>In the knob-store collection: the chunked route sets <c>vram.h3ChunkRows</c>, and the profiler counts it reads are
/// process-wide, which the non-parallel collection keeps to this test.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3ChunkedAttentionParityTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3ChunkedAttentionParityTests(ITestOutputHelper output) => _output = output;

    /// <summary>The label <see cref="AttentionLayer"/> opens around every head-major attention call.</summary>
    internal const string LayerScope = AttentionLayer.ProfilePrefix + "." + AttentionLayer.ProfileSdpaHeadMajor;

    /// <summary>DiT blocks in the tiny forward.</summary>
    internal const int Blocks = 2;

    /// <summary>Token-refiner blocks in the tiny forward; their attention never chunks.</summary>
    internal const int RefinerBlocks = 1;

    /// <summary>Query chunks per block in the tiny chunked forward: 15 rows at 4 are three full chunks and a 3-row tail.</summary>
    internal const int ChunksPerBlock = (MiniMaxH3Tiny.Seq + MiniMaxH3TinyForward.ChunkRows - 1) / MiniMaxH3TinyForward.ChunkRows;

    [Fact]
    public void ChunkedForwardMatchesDenseWithinTolerance()
    {
        float[] dense = RunFloats(MiniMaxH3TinyRoute.Dense);
        float[] chunked = RunFloats(MiniMaxH3TinyRoute.Chunked);

        Assert.Equal(dense.Length, chunked.Length);
        float maxDiff = 0f, maxAbs = 0f;
        for (int i = 0; i < dense.Length; i++)
        {
            Assert.True(float.IsFinite(chunked[i]), $"chunked output {i} is {chunked[i]}.");
            maxDiff = MathF.Max(maxDiff, MathF.Abs(dense[i] - chunked[i]));
            maxAbs = MathF.Max(maxAbs, MathF.Abs(dense[i]));
        }
        _output.WriteLine($"max |dense - chunked| {maxDiff:E3}; max |dense| {maxAbs:E3}");
        // The outputs are O(1) here, so the absolute bound is also a relative one.
        Assert.True(maxAbs > 0.1f, $"the dense output is degenerate: max |x| {maxAbs}.");
        Assert.True(maxDiff <= 1e-5f, $"the chunked forward differs from the dense one by {maxDiff} (max |dense| {maxAbs}).");
    }

    [Fact]
    public void ChunkedAttentionRunsThroughTheAttentionLayer()
    {
        long dense = CountLayerScopes(MiniMaxH3TinyRoute.Dense, null);
        long chunked = CountLayerScopes(MiniMaxH3TinyRoute.Chunked, null);

        // The token refiner's attention is always dense: one layer call. Each block's dense attention is one more; chunked,
        // each query chunk of each block is one.
        Assert.Equal(RefinerBlocks + Blocks, dense);
        Assert.Equal(RefinerBlocks + Blocks * ChunksPerBlock, chunked);
    }

    [Theory]
    [InlineData(MiniMaxH3TinyForward.ChunkRows, false)]
    [InlineData(MiniMaxH3TinyForward.ChunkRows, true)]
    [InlineData(MiniMaxH3Tiny.Seq % MiniMaxH3TinyForward.ChunkRows, false)]
    [InlineData(MiniMaxH3Tiny.Seq % MiniMaxH3TinyForward.ChunkRows, true)]
    public void LayerCallIsBitIdenticalToTheDirectCallOnCpu(int queryRows, bool biased)
    {
        using IBackend cpu = new HartsyInference.Core.Backends.Cpu.CpuBackend();
        AssertLayerCallMatchesDirectCall(cpu, queryRows, biased);
    }

    /// <summary>Runs one query chunk of H3's attention both ways on <paramref name="backend"/>: the direct head-major SDPA call
    /// <c>AttentionChunked</c> issued before (its exact arguments), and the layer call it issues now, into a caller output with
    /// the key/value buffers borrowed. Each real call runs under its own <see cref="AttentionEvidence"/> session, and the row
    /// each one executed (implementation, branch, numerics, route and shape, as the backend recorded it) must be the same; the
    /// outputs must be equal to the bit, and the layer must neither replace the output nor dispose an operand. With
    /// <paramref name="executedIsPlanned"/> the executed row must also be the one the backend plans for the old call (on
    /// CUDA, where the planner and the executor share row ids). Returns the executed row id.</summary>
    internal static string AssertLayerCallMatchesDirectCall(IBackend backend, int queryRows, bool biased, bool executedIsPlanned = false)
    {
        using MiniMaxH3Transformer transformer = MiniMaxH3DuoForwardTests.Transformer(Blocks);
        AttentionLayer layer = transformer.SelfAttention;
        int heads = MiniMaxH3Tiny.Heads, hd = MiniMaxH3Tiny.HeadDim, seq = MiniMaxH3Tiny.Seq;
        using Tensor q = Filled(new TensorShape(1, heads, queryRows, hd), 11);
        using Tensor k = Filled(new TensorShape(1, heads, seq, hd), 12);
        using Tensor v = Filled(new TensorShape(1, heads, seq, hd), 13);
        // A Duo-style tile of the additive bias: this chunk's [rows, seq] slice, with masked keys at a large negative.
        using Tensor? bias = biased ? Mask(queryRows, seq) : null;
        using Tensor direct = new(new TensorShape(1, heads, queryRows, hd), DType.F32);
        using Tensor viaLayer = new(new TensorShape(1, heads, queryRows, hd), DType.F32);

        // The old AttentionChunked call, verbatim.
        AttentionEvidenceEvent directRow = ExecutedRow(backend,
            () => backend.ScaledDotProductAttention(direct, q, k, v, bias, 1f / MathF.Sqrt(hd)));
        Tensor? returned = null;
        AttentionEvidenceEvent layerRow = ExecutedRow(backend, () => returned = layer.AttendHeadMajorOperands(backend, q, k, v,
            new AttentionCallContext { Bias = bias }, OperandOwnership.None, output: viaLayer));

        Assert.Equal(directRow.Site, layerRow.Site);
        Assert.Equal(directRow.Implementation, layerRow.Implementation);
        Assert.Equal(directRow.Branch, layerRow.Branch);
        // The layer call carries H3's F16 refusal, which the direct call never had; the permissions are otherwise the same.
        Assert.Equal(AttentionFormats.F16, layerRow.Numerics.Refused);
        Assert.Equal(directRow.Numerics, layerRow.Numerics with { Refused = directRow.Numerics.Refused });
        Assert.Equal(directRow.Route, layerRow.Route);
        Assert.Equal(directRow.DeclaredLowering, layerRow.DeclaredLowering);
        Assert.Equal((directRow.QueryTokens, directRow.KeyCapacity, directRow.QueryType, directRow.KvType),
            (layerRow.QueryTokens, layerRow.KeyCapacity, layerRow.QueryType, layerRow.KvType));
        Assert.Equal(queryRows, layerRow.QueryTokens);
        Assert.Equal(seq, layerRow.KeyCapacity);
        if (executedIsPlanned)
        {
            AttentionCall oldCall = AttentionCall.FromScaledDotProductAttention(direct, q, k, v, bias, 1f / MathF.Sqrt(hd), allowF16: false);
            Assert.Equal(backend.PlanAttention(in oldCall).RowId, layerRow.Implementation);
        }

        Assert.Same(viaLayer, returned);
        Assert.False(IsDisposed(q) || IsDisposed(k) || IsDisposed(v), "the layer disposed a borrowed operand.");
        Assert.Equal(direct.AsReadOnlySpan<byte>().ToArray(), viaLayer.AsReadOnlySpan<byte>().ToArray());
        return layerRow.Implementation!;
    }

    /// <summary>The one attention row <paramref name="run"/> executed, as the backend recorded it in an evidence session opened
    /// around that call alone. The collections these tests sit in are non-parallel, so no other test's call lands in it.</summary>
    private static AttentionEvidenceEvent ExecutedRow(IBackend backend, Action run)
    {
        AttentionEvidenceEvent[] events;
        using (AttentionEvidenceSession session = AttentionEvidence.Begin())
        {
            run();
            backend.Sync();
            events = session.Snapshot();
        }
        AttentionEvidenceEvent executed = Assert.Single(events, e => e.Kind == AttentionEvidenceKind.Execution);
        Assert.False(string.IsNullOrEmpty(executed.Implementation), "the executed row recorded no implementation.");
        return executed;
    }

    /// <summary>The number of <see cref="LayerScope"/> scopes one tiny forward on <paramref name="route"/> opens, with the stage
    /// profiler on for this call only. <paramref name="backend"/> null runs on the forward's own CPU backend.</summary>
    internal static long CountLayerScopes(MiniMaxH3TinyRoute route, IBackend? backend)
    {
        using MiniMaxH3TinyForward forward = new(route);
        long before = Calls();
        using (KnobProfile.Create("h3-chunked-attention-scope").With(EngineKnobs.StageProfile, true).Push())
        {
            (Tensor video, Tensor audio) = backend is null ? forward.Run() : forward.Run(backend, shard: null);
            video.Dispose();
            audio.Dispose();
        }
        return Calls() - before;

        static long Calls() => StageProfiler.Snapshot().Where(stage => stage.Label == LayerScope).Sum(stage => stage.Calls);
    }

    private static bool IsDisposed(Tensor tensor)
    {
        try
        {
            _ = tensor.AsReadOnlySpan<float>();
            return false;
        }
        catch (ObjectDisposedException)
        {
            return true;
        }
    }

    private static float[] RunFloats(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        (Tensor video, Tensor audio) = forward.Run();
        using (video)
        using (audio)
        {
            return [.. video.AsReadOnlySpan<float>(), .. audio.AsReadOnlySpan<float>()];
        }
    }

    private static Tensor Filled(TensorShape shape, int seed) =>
        MiniMaxH3DuoForwardTests.MakeTensor(shape, MiniMaxH3DuoForwardTests.Values(seed, (int)shape.ElementCount));

    private static Tensor Mask(int rows, int keys)
    {
        float[] values = new float[rows * keys];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < keys; c++)
            {
                values[r * keys + c] = (r + c) % 3 == 0 ? -1e9f : 0.01f * ((r * 7 + c) % 5);
            }
        }
        return MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(rows, keys), values);
    }
}

/// <summary>The CUDA twin: on the device the chunked attention also takes the layer route, and the layer call is bit-identical
/// to the direct call it replaced and plans the same row.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3ChunkedAttentionCudaTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3ChunkedAttentionCudaTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void ChunkedAttentionRunsThroughTheAttentionLayerOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        const int refiner = MiniMaxH3ChunkedAttentionParityTests.RefinerBlocks, blocks = MiniMaxH3ChunkedAttentionParityTests.Blocks;
        Assert.Equal(refiner + blocks, MiniMaxH3ChunkedAttentionParityTests.CountLayerScopes(MiniMaxH3TinyRoute.Dense, cuda));
        Assert.Equal(refiner + blocks * MiniMaxH3ChunkedAttentionParityTests.ChunksPerBlock,
            MiniMaxH3ChunkedAttentionParityTests.CountLayerScopes(MiniMaxH3TinyRoute.Chunked, cuda));
    }

    [CudaDeviceFact]
    public void LayerCallIsBitIdenticalToTheDirectCallOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        // A full chunk and the tail, each unbiased and with a Duo-style bias tile. The row is the one this tiny geometry plans
        // (2 heads of 96, 15 keys); a real H3 chunk (56 heads of 128, long keys) may plan another, which the A/B covers.
        foreach (int queryRows in new[] { MiniMaxH3TinyForward.ChunkRows, MiniMaxH3Tiny.Seq % MiniMaxH3TinyForward.ChunkRows })
        {
            foreach (bool biased in new[] { false, true })
            {
                string row = MiniMaxH3ChunkedAttentionParityTests.AssertLayerCallMatchesDirectCall(cuda, queryRows, biased,
                    executedIsPlanned: true);
                _output.WriteLine($"query rows {queryRows}, biased {biased}: executed row {row} (direct call and layer call)");
            }
        }
    }
}
