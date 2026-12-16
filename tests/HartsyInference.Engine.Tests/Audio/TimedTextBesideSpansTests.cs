using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>A timed decode hands back the transcript's own text beside its spans, so text the spans cannot spell (punctuation, a word that found no frames)
/// is not lost between the model and the result.</summary>
public sealed class TimedTextBesideSpansTests
{
    private static readonly AudioRequest Request = new() { Audio = new AudioClip { Data = [] }, WordTimestamps = true };

    private static SttSegment Word(string text, double start, double end) => new() { Text = text, Start = start, End = end, IsWord = true };

    [Fact]
    public void ARunnerWithTimedText_ReturnsItsOwnText_NotTheJoinedSpans()
    {
        CpuBackend backend = new();
        SttRunner runner = new((_, _, _) => "plain")
        {
            TimedWithText = (_, _, _) => ("¿Qué tal? Bien.", [Word("¿Qué", 0, 0.3), Word(" tal?", 0.3, 0.6)]),
        };
        (string Text, IReadOnlyList<SttSegment> Segments)? decoded = runner.TranscribeTimedWithText(backend, [], Request);
        Assert.Equal("¿Qué tal? Bien.", decoded!.Value.Text);
        Assert.Equal(2, decoded.Value.Segments.Count);
    }

    [Fact]
    public void ARunnerWithoutIt_JoinsTheSpans_AsBefore()
    {
        CpuBackend backend = new();
        SttRunner runner = new((_, _, _) => "plain") { Timed = (_, _, _) => [Word("Hello", 0, 0.4), Word(" world", 0.4, 0.9)] };
        Assert.Equal("Hello world", runner.TranscribeTimedWithText(backend, [], Request)!.Value.Text);
    }

    [Fact]
    public void ARunnerWithNoTimestamps_ReturnsNull()
    {
        CpuBackend backend = new();
        Assert.Null(new SttRunner((_, _, _) => "plain").TranscribeTimedWithText(backend, [], Request));
    }
}
