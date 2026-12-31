using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

// Apart from the unsafe part, which cannot await.
public sealed partial class GenericTransformerModelTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ThrowingHaltCallbackDoesNotStrandAnEvictedPeer(bool cancelPeer)
    {
        using Fixture f = new(0xA5A5u);
        StubTokenizer tokenizer = new();
        GenerationRequest request = Req(Prompt(3, 0xA5A5u, f.Cfg.VocabSize), 16);
        GenerationResult control = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(request);
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool);
        using CancellationTokenSource deadline = new(TimeSpan.FromSeconds(30));
        using CancellationTokenSource peer = new();
        CancellationToken ct = deadline.Token;
        InvalidOperationException failure = new("halt callback failed");
        Task<GenerationResult>? continuing = null, finishing = null;
        int seen = 0;
        GenerationRequest faulty = request with { Halted = () => seen == 2 ? throw failure : false };
        Task<GenerationResult> first = scheduler.SubmitAsync(faulty, _ =>
        {
            if (++seen != 1) return;
            // Join the next round. The reverse scan retires the last peer before asking the first request to halt.
            continuing = scheduler.SubmitAsync(request, null, ct);
            finishing = scheduler.SubmitAsync(request with { MaxTokens = 1 }, _ =>
            {
                if (cancelPeer) peer.Cancel();
            }, peer.Token);
        }, ct);

        Exception? error = await Record.ExceptionAsync(() => first.WaitAsync(ct));
        Assert.NotNull(finishing);
        Assert.NotNull(continuing);
        await Task.WhenAny(finishing, scheduler.Completion).WaitAsync(ct);
        Assert.True(finishing.IsCompleted, "The worker exited without completing the evicted peer.");
        if (cancelPeer)
        {
            OperationCanceledException cancelled = await Assert.ThrowsAnyAsync<OperationCanceledException>(() => finishing);
            Assert.Equal(peer.Token, cancelled.CancellationToken);
        }
        else
            Assert.Equal(control.TokenIds.Take(1), (await finishing).TokenIds);
        Assert.Same(failure, error);
        Assert.Equal(control.TokenIds, (await continuing.WaitAsync(ct)).TokenIds);
        Assert.True(scheduler.IsLoopAlive);
        Assert.Equal(0, scheduler.ActiveCount);
        Assert.Equal(0, scheduler.QueuedCount);
        Assert.Equal(pool.MaxPages, pool.FreePageCount);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OnlySharedDecodeFailuresFaultTheEntireRound(bool failSharedRound)
    {
        using Fixture f = new(0xA5A5u);
        StubTokenizer tokenizer = new();
        GenerationRequest request = Req(Prompt(3, 0xA5A5u, f.Cfg.VocabSize), 16);
        GenerationResult control = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(request);
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool);
        using CancellationTokenSource deadline = new(TimeSpan.FromSeconds(30));
        CancellationToken ct = deadline.Token;
        InvalidOperationException failure = new("decode error");
        scheduler.TestFaultInjector = count => failSharedRound && count == 2 ? failure : null;
        Task<GenerationResult>? joining = null;
        Task<GenerationResult> first = scheduler.SubmitAsync(request, _ =>
        {
            // The joining callback runs first in the next round, before the original request's next token.
            joining ??= scheduler.SubmitAsync(request, _ =>
            {
                if (!failSharedRound) throw failure;
            }, ct);
        }, ct);

        if (failSharedRound)
            Assert.Same(failure, await Record.ExceptionAsync(() => first.WaitAsync(ct)));
        else
            Assert.Equal(control.TokenIds, (await first.WaitAsync(ct)).TokenIds);
        Assert.NotNull(joining);
        Assert.Same(failure, await Record.ExceptionAsync(() => joining.WaitAsync(ct)));
        Assert.True(scheduler.IsLoopAlive);
        Assert.Equal(pool.MaxPages, pool.FreePageCount);
        GenerationResult retry = await scheduler.SubmitAsync(request, null, ct).WaitAsync(ct);
        Assert.Equal(control.TokenIds, retry.TokenIds);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CancellationWhileWaitingForTheDeviceSkipsPrefill(bool stopWorker)
    {
        using Fixture f = new(0xA5A5u);
        int[] prompt = Prompt(3, 0xA5A5u, f.Cfg.VocabSize);
        StubTokenizer tokenizer = new();
        GenerationRequest request = Req(prompt, 16);
        GenerationResult control = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(request);
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        using CancellationTokenSource cancel = new();
        using CancellationTokenSource deadline = new(TimeSpan.FromSeconds(30));
        TaskCompletionSource waiting = new(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource resume = new(TaskCreationOptions.RunContinuationsAsynchronously);
        async Task Gate(Action work)
        {
            waiting.TrySetResult();
            await resume.Task.WaitAsync(deadline.Token);
            work();
        }

        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool, gpuGate: Gate, maxQueued: 1);
        int prefill = 0;
        Task<GenerationResult> pending = scheduler.SubmitAsync(request with { OnPrefillCompleted = n => prefill = n }, null, cancel.Token);
        await waiting.Task.WaitAsync(deadline.Token);
        if (stopWorker)
        {
            Task<bool> stopping = Task.Run(scheduler.TryStop, deadline.Token);
            while (!scheduler.IsStopping) await Task.Delay(1, deadline.Token);
            resume.SetResult();
            await Assert.ThrowsAsync<SchedulerStoppedException>(() => pending.WaitAsync(deadline.Token));
            Assert.True(await stopping);
        }
        else
        {
            cancel.Cancel();
            resume.SetResult();
            OperationCanceledException error = await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pending.WaitAsync(deadline.Token));
            Assert.Equal(cancel.Token, error.CancellationToken);
        }
        Assert.Equal(0, prefill);
        Assert.Equal(0, scheduler.QueuedCount);
        Assert.Equal(pool.MaxPages, pool.FreePageCount);
        if (stopWorker) return;
        GenerationResult next = await scheduler.SubmitAsync(request, null, deadline.Token).WaitAsync(deadline.Token);
        Assert.Equal(control.TokenIds, next.TokenIds);
    }

    [Fact]
    public async Task TheScheduler_EndsAHaltedReplyWithItsResult_EvenWhenItsCallerAlsoCancelled()
    {
        using Fixture f = new(0xA5A5u);
        int[] prompt = Prompt(3, 0xA5A5u, f.Cfg.VocabSize);
        StubTokenizer tokenizer = new();
        GenerationResult full = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(Req(prompt, 16));
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool);
        using CancellationTokenSource cancel = new();
        int seen = 0;

        // A stop string's match cancels the request's token as well, so routes that do not read Halted still end there.
        GenerationResult halted = await scheduler.SubmitAsync(Req(prompt, 16) with { Halted = () => seen >= 3 },
            _ => { if (++seen >= 3) cancel.Cancel(); }, cancel.Token);

        Assert.Equal(full.TokenIds.Take(3), halted.TokenIds);
        Assert.True(halted.StoppedOnStopToken);
        Assert.True(halted.PrefillMilliseconds > 0);
    }

    // The graph capture fails on every attempt, as an invalidated capture does on a real GPU (another thread's legacy-stream copy
    // does it). The CPU backend has no device decode ops, so the injector refuses the capture at the scheduler's call site rather
    // than inside the model. Each request still decodes to the eager tokens, and once the budget runs out no request attempts another.
    [Fact]
    public async Task TheScheduler_DecodesEagerly_WhenItsCaptureFails_AndStopsRetrying()
    {
        using Fixture f = new(0x5EEDu);
        int[] prompt = Prompt(3, 0x5EEDu, f.Cfg.VocabSize);
        StubTokenizer tokenizer = new();
        GenerationResult eager = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(Req(prompt, 16));
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        int attempts = 0;
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool)
        {
            TestForceSupportsGraphDecode = true,
            TestGraphCaptureFailureInjector = () =>
            {
                attempts++;
                return new InvalidOperationException("CUDA error 901: CUDA_ERROR_STREAM_CAPTURE_INVALIDATED (simulated)");
            },
        };

        for (int request = 0; request < 5; request++)
        {
            GenerationResult result = await scheduler.SubmitAsync(Req(prompt, 16) with { GraphDecode = true }, null, CancellationToken.None);
            Assert.Equal(eager.TokenIds, result.TokenIds);
        }

        // Three refused captures exhaust the budget; the requests after them never attempt capture.
        Assert.Equal(StepGraphFailureBudget.MaxFailures, attempts);
    }

    // The capture runs out of device memory, as a capture whose arena, instantiation or launch does not fit does on a real GPU. The request
    // is not failed: it decodes to the eager tokens, graph admission stays on, no refusal is counted, and the requests during the back-off do
    // not try to capture.
    [Fact]
    public async Task TheScheduler_DecodesEagerly_WhenItsCaptureRunsOutOfDeviceMemory_AndBacksOff()
    {
        using Fixture f = new(0x0E0Eu);
        int[] prompt = Prompt(3, 0x0E0Eu, f.Cfg.VocabSize);
        StubTokenizer tokenizer = new();
        GenerationResult eager = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(Req(prompt, 16));
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        int attempts = 0;
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool)
        {
            TestForceSupportsGraphDecode = true,
            TestGraphCaptureFailureInjector = () =>
            {
                attempts++;
                return new OutOfVramException(32L << 20, 0);
            },
        };

        for (int request = 0; request < 5; request++)
        {
            GenerationResult result = await scheduler.SubmitAsync(Req(prompt, 16) with { GraphDecode = true }, null, CancellationToken.None);
            Assert.Equal(eager.TokenIds, result.TokenIds);
        }

        // The first request ran out; the next four fall inside its back-off and never attempt capture.
        Assert.Equal(1, attempts);
    }
}
