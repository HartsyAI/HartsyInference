using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The Nemotron real-weight classes share one collection, so xUnit runs them one after another: each opens the 7 GB NVFP4 file as about 11 GB of widened weights on the host, and two
/// at once (the default, one thread per class) held 28.8 GB. Each test disposes its pipeline before the next starts.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class NemotronRealWeightsCollection
{
    public const string Name = "Nemotron real weights";
}
