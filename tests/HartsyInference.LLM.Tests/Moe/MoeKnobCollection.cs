using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Tests that switch the MoE route knobs (numerics.moeIndexed, numerics.moeFused), which are process-wide: they run one at a time.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MoeKnobCollection
{
    public const string Name = "MoeKnobs";
}
