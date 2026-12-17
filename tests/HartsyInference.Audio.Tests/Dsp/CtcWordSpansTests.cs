using HartsyInference.Audio.Dsp.Alignment;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

public sealed class CtcWordSpansTests
{
    [Fact]
    public void Group_RunsEachWordFromItsFirstLabelsStartToItsLastLabelsEnd_AndSkipsUnlabelledWords()
    {
        CtcSpan[] spans = [new(5, 0, 2, 0f), new(6, 3, 4, 0f), new(7, 6, 9, 0f), new(5, 10, 12, 0f)];
        IReadOnlyList<(int Word, int Start, int End)> words = CtcWordSpans.Group(spans, [2, 0, 1, 1]);
        Assert.Equal([(0, 0, 4), (2, 6, 9), (3, 10, 12)], words);
    }

    [Fact]
    public void Group_RefusesCountsThatDoNotAddUpToTheSpans()
    {
        CtcSpan[] spans = [new(5, 0, 2, 0f), new(6, 3, 4, 0f)];
        Assert.Throws<ArgumentException>(() => CtcWordSpans.Group(spans, [1]));
        Assert.Throws<ArgumentException>(() => CtcWordSpans.Group(spans, [2, 1]));
    }

    [Fact]
    public void Group_OfNothing_IsEmpty() => Assert.Empty(CtcWordSpans.Group([], []));
}
