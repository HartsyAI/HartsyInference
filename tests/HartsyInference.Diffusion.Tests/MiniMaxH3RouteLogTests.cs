using System.Collections.Concurrent;
using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The H3 route log: one Info line per route and generation, another when the route changes or a generation starts, and a
/// planning failure written into the line rather than thrown. No weights are loaded; planning reads shapes only.</summary>
[Collection(DiffusionLogSinkCollection.Name)]
public sealed class MiniMaxH3RouteLogTests : IDisposable
{
    private readonly ConcurrentQueue<string> _info = new();

    public MiniMaxH3RouteLogTests() =>
        Logs.SetLogger((level, message) => { if (level == LogLevel.Info && message.StartsWith("[MiniMaxH3]", StringComparison.Ordinal)) _info.Enqueue(message); });

    public void Dispose() => Logs.SetLogger((_, message) => Console.Error.WriteLine(message));

    private static MiniMaxH3Transformer Tiny() => new(new MiniMaxH3Config { NumAttentionHeads = 2, AttentionHeadDim = 32 });

    [Fact]
    public void ARouteLogsOncePerGenerationAndAgainWhenItChanges()
    {
        using CpuBackend backend = new();
        using MiniMaxH3Transformer transformer = Tiny();

        transformer.LogRoute(backend, 64, int.MaxValue, 0, sparse: false, bias: null);
        transformer.LogRoute(backend, 64, int.MaxValue, 0, sparse: false, bias: null);
        Assert.Single(_info);
        Assert.Contains("seq=64 attention/MLP dense (unchunked)", _info.Single(), StringComparison.Ordinal);
        Assert.DoesNotContain("planning failed", _info.Single(), StringComparison.Ordinal);

        transformer.LogRoute(backend, 48, int.MaxValue, 0, sparse: false, bias: null);
        transformer.LogRoute(backend, 64, 24, 0, sparse: false, bias: null);
        transformer.LogRoute(backend, 64, 24, 0, sparse: false, bias: null);
        Assert.Equal(3, _info.Count);
        string chunked = _info.Last();
        Assert.Contains("attention/MLP chunked at 24 rows", chunked, StringComparison.Ordinal);
        Assert.Contains("tail chunk of 16 rows", chunked, StringComparison.Ordinal);

        transformer.ResetRouteLog();
        transformer.LogRoute(backend, 64, int.MaxValue, 0, sparse: false, bias: null);
        Assert.Equal(4, _info.Count);
    }

    [Fact]
    public void ASparseSessionSaysOnlyTheMlpIsChunked()
    {
        using CpuBackend backend = new();
        using MiniMaxH3Transformer transformer = Tiny();
        transformer.LogRoute(backend, 64, 24, 0, sparse: true, bias: null);
        string line = Assert.Single(_info);
        Assert.Contains("MLP chunked at 24 rows; attention via the sparse session", line, StringComparison.Ordinal);
    }

    [Fact]
    public void APlanningFailureIsLoggedNotThrown()
    {
        using CpuBackend inner = new();
        IBackend failing = RefusingPlanner.Wrap(inner);
        using MiniMaxH3Transformer transformer = Tiny();
        transformer.LogRoute(failing, 64, int.MaxValue, 0, sparse: false, bias: null);
        string line = Assert.Single(_info);
        Assert.Contains("planning failed (InvalidOperationException: planner refused)", line, StringComparison.Ordinal);
    }

    /// <summary>Forwards every call to a CPU backend except <see cref="IBackend.PlanAttention"/>, which throws.</summary>
    public class RefusingPlanner : DispatchProxy
    {
        private IBackend _inner = null!;

        public static IBackend Wrap(IBackend inner)
        {
            IBackend proxy = Create<IBackend, RefusingPlanner>();
            ((RefusingPlanner)(object)proxy)._inner = inner;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod!.Name == nameof(IBackend.PlanAttention)) throw new InvalidOperationException("planner refused");
            try
            {
                return targetMethod.Invoke(_inner, args);
            }
            catch (TargetInvocationException error) when (error.InnerException is not null)
            {
                throw error.InnerException;
            }
        }
    }
}
