using HartsyInference.API.Endpoints;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Engine.Audio;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>A request whose known text cannot be laid over its audio is the caller's to fix: 400, not a server fault.</summary>
public sealed class CohereKnownTextStatusTests
{
    [Fact]
    public void KnownTextThatCannotBeAligned_IsABadRequest()
    {
        CohereAsrTranscript transcript = new("hello", [], [new CohereAsrUnalignedWord("hello", 0)], "2 frames are too few for 40 CTC labels.");

        Exception refused = Assert.ThrowsAny<Exception>(() => SttCatalog.CohereTimedResult(transcript, knownText: true));

        Assert.Equal((400, "invalid_request_error"), GenerationErrors.Classify(refused));
    }
}
