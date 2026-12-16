using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Tests.PlacementChecks;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Which out-of-VRAM failures earn the one repeat of a whole audio run: every one, except the one a stage raises after it already tried its smallest memory plan. No GPU and no weights.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class AudioRuntimeRetryTests
{
    private readonly string _key = "retry-" + Guid.NewGuid().ToString("N");

    private static OutOfVramException Final(Exception? inner = null)
    {
        const string message = "The decode stage ran out of VRAM on parts of 128 latent frames.";
        return inner is null ? new OutOfVramException(message) { RetryCannotHelp = true } : new OutOfVramException(message, inner) { RetryCannotHelp = true };
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AFailureThatSaysARepeatCannotHelpRunsTheWorkOnce(bool wrapped)
    {
        OutOfVramException final = Final(new OutOfVramException(1 << 30, 1 << 20));
        Exception thrown = wrapped ? new AggregateException(new InvalidOperationException("worker failed", final)) : final;
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        Exception caught = await Assert.ThrowsAnyAsync<Exception>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key),
            _ => { runs++; return Task.FromException<int>(thrown); }, CancellationToken.None));

        Assert.Same(thrown, caught);
        Assert.Equal(1, runs);
    }

    [Fact]
    public async Task AnOrdinaryOutOfVramFailureInAnEarlierStageStillRetriesOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        int result = await runtime.RunAsync(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            runs++;
            return runs == 1 ? Task.FromException<int>(new OutOfVramException(1 << 30, 1 << 20)) : Task.FromResult(42);
        }, CancellationToken.None);

        Assert.Equal(42, result);
        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task ARetryThatThenReachesTheFinalFailureStopsThere()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        OutOfVramException caught = await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key), _ =>
        {
            runs++;
            return Task.FromException<int>(runs == 1 ? new OutOfVramException(1 << 30, 1 << 20) : Final());
        }, CancellationToken.None));

        Assert.True(caught.RetryCannotHelp);
        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task AnOrdinaryOutOfVramFailureIsRetriedOnlyOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int runs = 0;

        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(backend, new AudioJob(runtime.Mdx, _key),
            _ => { runs++; return Task.FromException<int>(new OutOfVramException(1 << 30, 1 << 20)); }, CancellationToken.None));

        Assert.Equal(2, runs);
    }

    [Fact]
    public async Task AStreamThatFailsWithTheFinalFailureBeforeItsFirstItemIsOpenedOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int opened = 0;

        await Assert.ThrowsAsync<OutOfVramException>(async () =>
        {
            await foreach (int _ in runtime.RunStreamAsync(backend, new AudioJob(runtime.Mdx, _key), _ => Stream(() => opened++, Final()), CancellationToken.None))
            {
            }
        });

        Assert.Equal(1, opened);
    }

    [Fact]
    public async Task AStreamThatRunsOutOfVramInAnOrdinaryWayIsOpenedAgainOnce()
    {
        AudioRuntime runtime = new();
        using CpuBackend backend = new();
        int opened = 0;

        await Assert.ThrowsAsync<OutOfVramException>(async () =>
        {
            await foreach (int _ in runtime.RunStreamAsync(backend, new AudioJob(runtime.Mdx, _key),
                _ => Stream(() => opened++, new OutOfVramException(1 << 30, 1 << 20)), CancellationToken.None))
            {
            }
        });

        Assert.Equal(2, opened);
    }

    private static async IAsyncEnumerable<int> Stream(Action opened, Exception failure)
    {
        opened();
        await Task.Yield();
        throw failure;
#pragma warning disable CS0162
        yield break;
#pragma warning restore CS0162
    }
}
