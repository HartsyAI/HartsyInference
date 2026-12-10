using HartsyInference.Core.Configuration;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary><c>numerics.movieRollF32Weights</c> keeps the released DiT in F32 (a quality reference for what the F16 cast costs): off by default, so the product still casts.</summary>
public sealed class MovieRollF32WeightsKnobTests
{
    [Fact]
    public void TheDefaultKeepsTheProductsF16Cast()
    {
        KnobStore.ResetOverrides();
        Assert.False(EngineKnobs.MovieRollF32Weights.Value);
    }

    [Fact]
    public void SettingItKeepsTheWeightsInF32()
    {
        try
        {
            KnobStore.Set(EngineKnobs.MovieRollF32Weights, true);
            Assert.True(EngineKnobs.MovieRollF32Weights.Value);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }
}
