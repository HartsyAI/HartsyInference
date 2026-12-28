using HartsyInference.API.Endpoints;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.API.Tests;

/// <summary>A card that is full right now is a passing state the caller can retry, not a fault in the request: 503, not the 400 every other engine exception gets.</summary>
public sealed class OutOfVramStatusTests
{
    [Theory]
    [InlineData("host")]
    [InlineData("commit")]
    [InlineData("pinned")]
    public void OnlyPendingHostReservationsMakeTheSameRequestRetryable(string resource)
    {
        Exception busy = MemoryReservation.Refusal(new MemoryClaim(resource, 70, 100), 40, 60);
        Assert.Equal((503, "server_error"), GenerationErrors.Classify(busy));
        Exception tooLarge = MemoryReservation.Refusal(new MemoryClaim(resource, 101, 100), 40, 60);
        Assert.Equal((400, "invalid_request_error"), GenerationErrors.Classify(tooLarge));
        OutOfHostMemoryException cap = new("over configured limit", 70, 100, 40);
        Assert.Equal((400, "invalid_request_error"), GenerationErrors.Classify(cap));
    }

    [Fact]
    public void AnOutOfVramException_IsAServiceUnavailable_AndOtherEngineErrorsKeepTheirStatus()
    {
        Assert.Equal((503, "server_error"), HartsyInference.API.Endpoints.GenerationErrors.Classify(new OutOfVramException("Nemotron Decision: a read of 8035 tokens needs about 2000 MiB")));
        Assert.Equal((503, "server_error"), HartsyInference.API.Endpoints.GenerationErrors.Classify(new OutOfVramException(1L << 30, 1L << 20, 12L << 30)));
        Assert.Equal(400, HartsyInference.API.Endpoints.GenerationErrors.Classify(new HartsyInferenceException("no checkpoint")).Status);
        Assert.Equal(501, HartsyInference.API.Endpoints.GenerationErrors.Classify(new NotSupportedException("limit")).Status);
    }
}
