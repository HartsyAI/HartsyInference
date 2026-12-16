using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A decision that finds the card full sweeps the engine's device buffers and tries once more; a card that is still full is the caller's error.</summary>
public sealed class DecisionServiceMemoryRetryTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "decision-retry-" + Guid.NewGuid().ToString("N"));

    public DecisionServiceMemoryRetryTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private sealed class Pipeline(int failures, List<string> log) : IDecisionPipeline
    {
        private int _failures = failures;

        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            log.Add("decide");
            if (_failures-- > 0) throw new OutOfVramException("Nemotron Decision: a read of 8035 tokens needs about 2000 MiB of device memory");
            return "{\"answers\":{}}";
        }

        public void Dispose() => log.Add("dispose");
    }

    private ModelSpec Spec() => new() { Requested = "x", Modality = Modality.Decision, LocalPath = _directory };

    [Fact]
    public async Task AFullCard_SweepsTheEnginesDeviceBuffersAndTriesOnce_WithoutDisposingAnyPipeline()
    {
        List<string> log = [];
        int opened = 0;
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => { log.Add("open"); return new Pipeline(opened++ == 0 ? 1 : 0, log); };

        string answer = await service.DecideAsync(Spec(), """{"state":"s","questions":{}}""");

        Assert.Equal("{\"answers\":{}}", answer);
        Assert.Equal(["open", "decide", "decide"], log);
    }

    [Fact]
    public async Task ACardThatIsStillFull_ReportsTheOutOfVramError_AfterOneRetryOnly()
    {
        List<string> log = [];
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => { log.Add("open"); return new Pipeline(int.MaxValue, log); };

        OutOfVramException error = await Assert.ThrowsAsync<OutOfVramException>(() => service.DecideAsync(Spec(), """{"state":"s","questions":{}}"""));

        Assert.Contains("8035 tokens", error.Message);
        Assert.Equal(2, log.Count(static e => e == "decide"));
    }

    [Fact]
    public async Task AnyOtherError_IsNotRetried()
    {
        int decides = 0;
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        service.Opener = (_, _) => new ThrowingPipeline(() => decides++);

        await Assert.ThrowsAsync<ArgumentException>(() => service.DecideAsync(Spec(), """{"state":"s","questions":{}}"""));

        Assert.Equal(1, decides);
    }

    private sealed class ThrowingPipeline(Action counted) : IDecisionPipeline
    {
        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            counted();
            throw new ArgumentException("malformed");
        }

        public void Dispose() { }
    }
}
