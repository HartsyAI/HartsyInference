using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Tests that read the process-wide device pool run alone: another class's allocations meanwhile would count against a
/// pool-growth check.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ProcessPoolCollection
{
    public const string Name = "ProcessPool";
}
