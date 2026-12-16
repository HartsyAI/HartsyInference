using HartsyInference.Core.Configuration;
using Xunit;

namespace HartsyInference.Core.Tests;

/// <summary><see cref="KnobProfile.SameSettings"/>: two profiles built apart with the same pins are the same settings whatever their names,
/// a different value or one more pin is not, and no profile is the same as an empty one. A cache keyed on the current profile (the Qwen4
/// step graph's captured segments) relies on it, since a recipe builds an equal profile on every call.</summary>
public sealed class KnobProfileTests
{
    [Fact]
    public void SameSettings_ComparesThePinsNotTheInstanceOrTheName()
    {
        KnobProfile one = KnobProfile.Create("one").With(EngineKnobs.SsmScanStaged, false).With(EngineKnobs.Qwen4StepGraph, true);
        KnobProfile two = KnobProfile.Create("two").With(EngineKnobs.Qwen4StepGraph, true).With(EngineKnobs.SsmScanStaged, false);
        Assert.NotSame(one, two);
        Assert.True(KnobProfile.SameSettings(one, two));
        Assert.True(KnobProfile.SameSettings(one, one));

        Assert.False(KnobProfile.SameSettings(one, KnobProfile.Create("one").With(EngineKnobs.SsmScanStaged,
            true).With(EngineKnobs.Qwen4StepGraph, true)));
        Assert.False(KnobProfile.SameSettings(one, KnobProfile.Create("one").With(EngineKnobs.SsmScanStaged, false)));
        Assert.False(KnobProfile.SameSettings(one, null));
    }

    [Fact]
    public void SameSettings_NoProfileIsTheSameAsAnEmptyOne()
    {
        Assert.True(KnobProfile.SameSettings(null, null));
        Assert.True(KnobProfile.SameSettings(null, KnobProfile.Create("empty")));
        Assert.True(KnobProfile.SameSettings(KnobProfile.Create("empty"), null));
        Assert.False(KnobProfile.SameSettings(null, KnobProfile.Create("pinned").With(EngineKnobs.SsmScanStaged, true)));
    }
}
