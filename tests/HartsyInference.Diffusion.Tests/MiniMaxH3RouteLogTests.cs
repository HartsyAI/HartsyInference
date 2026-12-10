using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The H3 route log names the attention rows its forward's calls actually ran, never a plan made before them: the logged rows
/// equal the rows the backend recorded as executed (attention evidence, attributed to this test's thread). It logs once per route and
/// generation, again when the route or the rows change, and again after <c>ResetRouteLog</c>.</summary>
/// <remarks>In the knob-store collection: the chunked route sets <c>vram.h3ChunkRows</c>, and the evidence session is process-wide,
/// which the non-parallel collection keeps to this class. Nothing here swaps the logger; the line is read from the transformer.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3RouteLogTests
{
    private const string Component = "h3-route-log-test";

    [Fact]
    public void TheTallyCountsRowsInFirstRunOrderAndOnlyInsideAWindow()
    {
        AttentionRowTally.End(); // closes a window an earlier test on this thread may have left open
        AttentionRowTally.Ran("outside");
        Assert.True(AttentionRowTally.End().IsEmpty);

        AttentionRowTally.Begin();
        foreach (string id in new[] { "a", "b", "a", "c", "d", "e", "e", "a" })
            AttentionRowTally.Ran(id);
        AttentionRowSnapshot rows = AttentionRowTally.End();
        Assert.Equal("a ×3, b ×1, c ×1, d ×1, other rows ×2", rows.Describe());

        AttentionRowTally.Ran("after");
        AttentionRowTally.Begin();
        AttentionRowTally.Ran("a");
        AttentionRowSnapshot again = AttentionRowTally.End();
        Assert.Equal("a ×1", again.Describe());
        // The key compares which rows ran, not how often.
        AttentionRowTally.Begin();
        AttentionRowTally.Ran("a");
        AttentionRowTally.Ran("a");
        Assert.Equal(again.Rows, AttentionRowTally.End().Rows);
    }

    [Theory]
    [InlineData(MiniMaxH3TinyRoute.Dense)]
    [InlineData(MiniMaxH3TinyRoute.Chunked)]
    public void TheLoggedRowsAreTheRowsThatRanOnTheCpu(MiniMaxH3TinyRoute route)
    {
        using MiniMaxH3TinyForward forward = new(route);
        AssertLoggedRowsRan(forward, () => Dispose(forward.Run()));
    }

    /// <summary>A sharded forward logs one line per shard, each with the rows its own blocks ran: the refiner and block 0 on shard A
    /// (split at block 1), the remaining block on shard B, and between them every executed call.</summary>
    [Fact]
    public void EachShardLogsTheRowsItsOwnBlocksRan()
    {
        using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Sharded);
        List<(string Id, int Count)> ran = Executed(forward, () => Dispose(forward.Run()));
        Assert.Equal([("cpu.simd", MiniMaxH3ChunkedAttentionParityTests.RefinerBlocks + MiniMaxH3ChunkedAttentionParityTests.Blocks)], ran);

        Assert.True(forward.Transformer.LastRouteLines.TryGetValue("shard A", out string? a), "no shard A line was logged.");
        Assert.True(forward.Transformer.LastRouteLines.TryGetValue("shard B", out string? b), "no shard B line was logged.");
        Assert.StartsWith("[MiniMaxH3] shard A: ", a, StringComparison.Ordinal);
        Assert.StartsWith("[MiniMaxH3] shard B: ", b, StringComparison.Ordinal);
        Assert.EndsWith($"attention rows that ran: cpu.simd ×{MiniMaxH3ChunkedAttentionParityTests.RefinerBlocks + 1}.", a, StringComparison.Ordinal);
        Assert.EndsWith($"attention rows that ran: cpu.simd ×{MiniMaxH3ChunkedAttentionParityTests.Blocks - 1}.", b, StringComparison.Ordinal);
    }

    [Fact]
    public void ARouteLogsOncePerGenerationAndAgainWhenItChanges()
    {
        using MiniMaxH3TinyForward forward = new(MiniMaxH3TinyRoute.Dense);
        Dispose(forward.Run());
        Dispose(forward.Run());
        Assert.Equal(1, forward.Transformer.RouteLinesLogged);
        Assert.Contains("seq=15 attention/MLP dense (unchunked)", forward.Transformer.LastRouteLine, StringComparison.Ordinal);

        KnobStore.Set(EngineKnobs.H3ChunkRows, (int?)MiniMaxH3TinyForward.ChunkRows);
        try
        {
            Dispose(forward.Run());
            Dispose(forward.Run());
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.H3ChunkRows);
        }
        Assert.Equal(2, forward.Transformer.RouteLinesLogged);
        Assert.Contains($"attention/MLP chunked at {MiniMaxH3TinyForward.ChunkRows} rows", forward.Transformer.LastRouteLine,
            StringComparison.Ordinal);

        forward.Transformer.ResetRouteLog();
        Dispose(forward.Run());
        Assert.Equal(3, forward.Transformer.RouteLinesLogged);
    }

    /// <summary>Runs <paramref name="run"/> under an evidence session attributed to this thread, then checks that the route line
    /// names exactly the executed rows, in first-run order, with their counts.</summary>
    internal static void AssertLoggedRowsRan(MiniMaxH3TinyForward forward, Action run, IBackend? sync = null)
    {
        List<(string Id, int Count)> ran = Executed(forward, run, sync);
        Assert.NotEmpty(ran);
        string expected = string.Join(", ", ran.Select(r => $"{r.Id} ×{r.Count}"));
        string? line = forward.Transformer.LastRouteLine;
        Assert.NotNull(line);
        Assert.EndsWith($"attention rows that ran: {expected}.", line, StringComparison.Ordinal);
    }

    /// <summary>The rows the backend recorded as executed while <paramref name="run"/> ran on this thread, in first-run order with
    /// their counts; the route log is reset first, so the run logs its lines.</summary>
    private static List<(string Id, int Count)> Executed(MiniMaxH3TinyForward forward, Action run, IBackend? sync = null)
    {
        forward.Transformer.ResetRouteLog();
        AttentionEvidenceEvent[] events;
        using (AttentionEvidenceSession session = AttentionEvidence.Begin())
        {
            using (AttentionEvidence.Context(Component))
            {
                run();
            }
            sync?.Sync();
            events = session.Snapshot();
        }
        List<(string Id, int Count)> ran = [];
        foreach (AttentionEvidenceEvent e in events)
        {
            if (e.Kind != AttentionEvidenceKind.Execution || e.Component != Component || e.Implementation is null) continue;
            int at = ran.FindIndex(r => r.Id == e.Implementation);
            if (at < 0) ran.Add((e.Implementation, 1));
            else ran[at] = (e.Implementation, ran[at].Count + 1);
        }
        return ran;
    }

    private static void Dispose((Tensor Video, Tensor Audio) outputs)
    {
        outputs.Video.Dispose();
        outputs.Audio.Dispose();
    }
}

/// <summary>The same check on CUDA, where a row's admission reads free VRAM at the call: the logged rows must be the rows the device
/// ran, on the dense and the chunked route.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3RouteLogCudaTests
{
    [CudaDeviceFact]
    public void TheLoggedRowsAreTheRowsThatRanOnCudaDense() => OnCuda(MiniMaxH3TinyRoute.Dense);

    [CudaDeviceFact]
    public void TheLoggedRowsAreTheRowsThatRanOnCudaChunked() => OnCuda(MiniMaxH3TinyRoute.Chunked);

    private static void OnCuda(MiniMaxH3TinyRoute route)
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using MiniMaxH3TinyForward forward = new(route);
        MiniMaxH3RouteLogTests.AssertLoggedRowsRan(forward, () =>
        {
            (Tensor video, Tensor audio) = forward.Run(cuda, shard: null);
            video.Dispose();
            audio.Dispose();
        }, cuda);
    }
}
