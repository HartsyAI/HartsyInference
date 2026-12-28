using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A decision that finds the card full reports it to the caller (a 503) and touches nothing else: no sweep, no retry, no pipeline disposed.</summary>
public sealed class DecisionServiceMemoryTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "decision-memory-" + Guid.NewGuid().ToString("N"));

    public DecisionServiceMemoryTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private sealed class Pipeline(Exception failure, List<string> log) : IDecisionPipeline
    {
        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            log.Add("decide");
            throw failure;
        }

        public void Dispose() => log.Add("dispose");
    }

    [Fact]
    public void ClefMissCopiesCannotSpendOtherLoadsCommitOrReclaimableFilePages()
    {
        const long gib = 1L << 30;
        HostMemoryReading room = new(64 * gib, 12 * gib, 3 * gib) { AnonymousRoomBytes = 24 * gib };
        Assert.Equal(3 * gib, DecisionService.ExpertHostLimit(room, null));
        Assert.Equal(4 * gib, DecisionService.ExpertHostLimit(room with { AvailableCommitBytes = null }, null));
        Assert.Equal(gib, DecisionService.ExpertHostLimit(room, new MemoryPolicy { ExpertCacheRam = "1GiB" }));
        Assert.Equal(0, DecisionService.ExpertHostLimit(room with { AvailableBytes = null }, null));
        Assert.Equal(0, DecisionService.ExpertHostLimit(room with { AvailableCommitBytes = 0 }, null));
        Assert.Equal(0, DecisionService.ExpertHostLimit(room with { AvailableBytes = 8 * gib }, null));
    }

    private ModelSpec Spec() => new() { Requested = "x", Modality = Modality.Decision, LocalPath = _directory };

    [Theory]
    [InlineData(typeof(OutOfVramException))]
    [InlineData(typeof(ArgumentException))]
    public async Task AFailedDecision_IsReportedOnce_WithoutASweepARetryOrADisposedPipeline(Type failure)
    {
        List<string> log = [];
        Exception error = failure == typeof(OutOfVramException)
            ? new OutOfVramException("Nemotron Decision: a read of 8035 tokens needs about 2000 MiB of device memory")
            : new ArgumentException("Nemotron Decision: a read of 100000 tokens never fits");
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => { log.Add("open"); return new Pipeline(error, log); };

        Exception thrown = await Assert.ThrowsAsync(failure, () => service.DecideAsync(Spec(), """{"state":"s","questions":{}}"""));

        Assert.Same(error, thrown);
        Assert.Equal(["open", "decide"], log);
    }
}
