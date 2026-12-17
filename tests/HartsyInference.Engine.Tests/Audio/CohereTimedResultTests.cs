using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Engine.Audio;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>How the engine turns a Cohere Transcribe word transcript into its timed result: the separators the model chose and the refusal of known text that cannot be laid over the audio.</summary>
public sealed class CohereTimedResultTests
{
    [Fact]
    public void Segments_CarryTheSeparatorTheModelPutBeforeEachWord_SoMixedScriptsAreNotRespelled()
    {
        // A mixed clip: Japanese words (no separator), then English ones (a space), the join between the scripts as the model decided it.
        CohereAsrTranscript transcript = new("今日は hello world",
        [
            new("今日", 0.0, 0.4, string.Empty), new("は", 0.4, 0.5, string.Empty), new("hello", 0.6, 0.9, " "), new("world", 0.9, 1.3, " "),
        ], [], null);

        (string text, IReadOnlyList<SttSegment> segments) = SttCatalog.CohereTimedResult(transcript, knownText: false);

        Assert.Equal("今日は hello world", text);
        Assert.Equal(["今日", "は", " hello", " world"], segments.Select(s => s.Text));
        Assert.All(segments, s => Assert.True(s.IsWord));
        Assert.Equal(0.6, segments[2].Start);
        Assert.Equal(1.3, segments[3].End);
    }

    [Fact]
    public void KnownTextThatLeftWordsWithoutFrames_IsRefusedAsAnArgumentException_WithTheReason()
    {
        CohereAsrTranscript transcript = new("one two", [], [new CohereAsrUnalignedWord("one", 0), new CohereAsrUnalignedWord("two", 1)],
            "3 frames are too few for 7 CTC labels with 0 adjacent repeats, even with each frame split in two.");

        ArgumentException refused = Assert.Throws<ArgumentException>(() => SttCatalog.CohereTimedResult(transcript, knownText: true));

        Assert.Contains("too few", refused.Message, StringComparison.Ordinal);
        // The same transcript from a plain decode is not refused: its unaligned words are left untimed.
        (string text, IReadOnlyList<SttSegment> segments) = SttCatalog.CohereTimedResult(transcript, knownText: false);
        Assert.Equal("one two", text);
        Assert.Empty(segments);
    }
}
