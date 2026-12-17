using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The pipeline a CUDA decision GGUF is wrapped in runs on its own backend, whatever backend the caller passes, and releases the pipeline, then that backend.</summary>
public sealed class OwnBackendDecisionPipelineTests
{
    private sealed class Pipeline(List<string> log, IBackend ownBackend) : IDecisionPipeline
    {
        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            log.Add(ReferenceEquals(backend, ownBackend) ? "decide on own" : "decide on caller's");
            return "{}";
        }

        public void Dispose() => log.Add("pipeline disposed");
    }

    [Fact]
    public void Decide_RunsOnTheOwnBackend_AndDisposeReleasesThePipeline()
    {
        List<string> log = [];
        using CpuBackend callers = new();
        CpuBackend own = new();
        OwnBackendDecisionPipeline wrapper = new(new Pipeline(log, own), own);

        wrapper.Decide(callers, "{}");
        wrapper.Dispose();

        Assert.Equal(["decide on own", "pipeline disposed"], log);
    }
}
