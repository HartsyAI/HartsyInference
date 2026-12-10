using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Tests that capture CUDA graphs run alone: a capture forbids the device calls another test thread makes meanwhile.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class Qwen4StepGraphCollection
{
    public const string Name = "Qwen4StepGraph";
}
