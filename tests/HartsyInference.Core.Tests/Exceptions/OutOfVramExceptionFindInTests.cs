using HartsyInference.Core.Exceptions;
using Xunit;

namespace HartsyInference.Core.Tests.Exceptions;

/// <summary>The one search for an out-of-VRAM failure that the stage helper and the audio runtime share.</summary>
public sealed class OutOfVramExceptionFindInTests
{
    [Fact]
    public void ItFindsTheFailureItselfAndReturnsTheSameObject()
    {
        OutOfVramException oom = new(2, 1);
        Assert.Same(oom, OutOfVramException.FindIn(oom));
    }

    [Fact]
    public void ItFindsTheFailureBehindInnerExceptions()
    {
        OutOfVramException oom = new(2, 1);
        Exception wrapped = new InvalidOperationException("a", new InvalidOperationException("b", oom));
        Assert.Same(oom, OutOfVramException.FindIn(wrapped));
    }

    [Fact]
    public void ItFindsTheFailureInAnyBranchOfAnAggregate()
    {
        OutOfVramException oom = new(2, 1);
        Exception tree = new AggregateException(
            new InvalidOperationException("first"),
            new AggregateException(new InvalidOperationException("second", oom)));
        Assert.Same(oom, OutOfVramException.FindIn(tree));
    }

    [Fact]
    public void ItReturnsNullForNullAndForOtherFailures()
    {
        Assert.Null(OutOfVramException.FindIn(null));
        Assert.Null(OutOfVramException.FindIn(new AggregateException(new InvalidOperationException("x"))));
    }

    [Fact]
    public void ItStopsLookingAfterEightLevels()
    {
        Exception chain = new OutOfVramException(2, 1);
        for (int i = 0; i < 9; i++) chain = new InvalidOperationException("level", chain);
        Assert.Null(OutOfVramException.FindIn(chain));
    }
}
