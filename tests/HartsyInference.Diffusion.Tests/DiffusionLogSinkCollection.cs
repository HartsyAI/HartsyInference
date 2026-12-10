using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The one collection for every Diffusion test that swaps the process-wide logger (<see cref="HartsyInference.Core.Logging.Logs.SetLogger"/>). It runs
/// without parallelization, so another class's sampler never logs into the sink while a test asserts on it.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class DiffusionLogSinkCollection
{
    public const string Name = "DiffusionLogSink";
}
