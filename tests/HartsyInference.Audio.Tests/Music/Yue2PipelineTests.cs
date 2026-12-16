using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A whole tiny YuE2 song on the CPU: a request cancelled in the middle of a prefill leaves the pipeline usable, and a disposed one refuses.</summary>
public sealed class Yue2PipelineTests
{
    /// <summary>No planning pass and no guidance, a handful of tokens: one prefill, five codec tokens, one acoustic chunk.</summary>
    private static Yue2Request Request() => new()
    {
        Style = "pop",
        Lyrics = "la",
        Cot = Yue2Cot.Off,
        CfgScale = 1f,
        Seed = 5,
        MaxDurationSeconds = 0.2,
        OdeSteps = 2,
        SemanticSampling = Yue2Sampling.Semantic with { MinTokens = 0 },
    };

    /// <summary>q, k, v, o, gate, up and down.</summary>
    private const int LinearsPerLayer = 7;

    /// <summary>The CPU backend, with <paramref name="onLinear"/> called ahead of every Linear.</summary>
    private static IBackend Watching(CpuBackend cpu, Action onLinear) => ForwardingBackend.Create(cpu, hook: (_, _, _, _) =>
    {
        onLinear();
        return false;
    });

    [Fact]
    public void ARequestCancelledBetweenTheLayersOfAPrefillThrowsAndTheNextOneMatchesAFreshPipeline()
    {
        using CpuBackend cpu = new();
        using Yue2Pipeline reused = TinyYue2.Pipeline();
        using CancellationTokenSource cancel = new();
        int linears = 0;
        IBackend cancelling = Watching(cpu, () =>
        {
            // The first Linear is inside the first layer: the token is cancelled while the prefill is running, not before it started.
            if (++linears == 1) cancel.Cancel();
        });

        Assert.Throws<OperationCanceledException>(() => reused.Generate(cancelling, Request(), cancel: cancel.Token));
        // The seven projections of the first layer and nothing after them: the second layer and the head never ran.
        Assert.InRange(linears, 1, LinearsPerLayer);

        Yue2Result again = reused.Generate(cpu, Request());
        using Yue2Pipeline fresh = TinyYue2.Pipeline();
        Yue2Result expected = fresh.Generate(cpu, Request());

        Assert.NotEmpty(again.Left);
        Assert.Equal(expected.Left, again.Left);
        Assert.Equal(expected.Right, again.Right);
    }

    [Fact]
    public void TheProgressCallbackPassesSemanticAcousticAndDecodeInOrderAndChangesNoSample()
    {
        using CpuBackend cpu = new();
        using Yue2Pipeline pipeline = TinyYue2.Pipeline();
        List<(string Stage, int Done, int Total)> ticks = [];

        Yue2Result watched = pipeline.Generate(cpu, Request(), (stage, done, total) => ticks.Add((stage, done, total)));
        Yue2Result silent = pipeline.Generate(cpu, Request());

        Assert.Equal(["semantic", "acoustic", "decode"], ticks.Select(t => t.Stage).Distinct());
        int[] rank = [.. ticks.Select(t => Array.IndexOf(new[] { "semantic", "acoustic", "decode" }, t.Stage))];
        Assert.Equal(rank.Order(), rank);
        foreach (IGrouping<string, (string Stage, int Done, int Total)> stage in ticks.GroupBy(t => t.Stage))
        {
            int[] done = [.. stage.Select(t => t.Done)];
            Assert.Equal(done.Order(), done);
            Assert.All(stage, t => Assert.InRange(t.Done, 1, t.Total));
        }
        // Semantic may stop on the end token before its budget; the acoustic steps and the decode tiles always finish.
        (string Stage, int Done, int Total) semantic = ticks.Last(t => t.Stage == "semantic");
        Assert.True(semantic.Done <= semantic.Total);
        Assert.All(new[] { "acoustic", "decode" }, name =>
        {
            (string Stage, int Done, int Total) last = ticks.Last(t => t.Stage == name);
            Assert.Equal(last.Total, last.Done);
        });
        Assert.NotEmpty(watched.Left);
        Assert.Equal(silent.Left, watched.Left);
        Assert.Equal(silent.Right, watched.Right);
    }

    [Fact]
    public void ADisposedPipelineRefusesAFurtherCall()
    {
        using CpuBackend cpu = new();
        Yue2Pipeline pipeline = TinyYue2.Pipeline();
        Assert.NotEmpty(pipeline.Generate(cpu, Request()).Left);

        pipeline.Dispose();
        pipeline.Dispose();

        Assert.Throws<ObjectDisposedException>(() => pipeline.Generate(cpu, Request()));
        Assert.Throws<ObjectDisposedException>(() => pipeline.BudgetFor(Request()));
        // Planning is off in this request: only the guard itself can refuse it.
        Assert.Throws<ObjectDisposedException>(() => pipeline.PlanScore(cpu, Request()));
    }
}
