using HartsyInference.Engine.Features.DuoConversation;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Cutting a live microphone stream into turns: the energy VAD closes a turn after the silence, keeps the onset padding and holds little
/// audio outside speech; the client mode takes everything between marks.</summary>
public sealed class DuoLiveTurnSegmenterTests
{
    private const int Rate = 16_000;

    [Fact]
    public void Vad_ClosesATurnAfterTheSilence_InPiecesOfAnySize()
    {
        DuoLiveTurnSegmenter segmenter = new(DuoLiveTurnMode.Vad, silenceMs: 400);
        float[] stream = [.. Silence(0.5), .. Tone(1.0), .. Silence(1.0)];
        List<DuoLiveSpeech> turns = [];
        for (int at = 0; at < stream.Length; at += 777)
        {
            turns.AddRange(segmenter.Push(stream.AsSpan(at, Math.Min(777, stream.Length - at))));
        }

        DuoLiveSpeech turn = Assert.Single(turns);
        // The tone starts at 0.5 s; the turn starts up to the 100 ms padding (plus one 32 ms window) before it and lasts about the tone.
        Assert.InRange(turn.StartSample, (0.5 - 0.14) * Rate, 0.5 * Rate);
        Assert.InRange(turn.Pcm.Length, 1.0 * Rate, 1.3 * Rate);
        Assert.False(segmenter.InTurn);
        Assert.Null(segmenter.EndTurn());
    }

    [Fact]
    public void Vad_EndTurnFlushesOpenSpeech()
    {
        DuoLiveTurnSegmenter segmenter = new(DuoLiveTurnMode.Vad);
        Assert.Empty(segmenter.Push(Tone(0.6)));
        Assert.True(segmenter.InTurn);
        DuoLiveSpeech? turn = segmenter.EndTurn();
        Assert.NotNull(turn);
        Assert.InRange(turn.Pcm.Length, 0.5 * Rate, 0.6 * Rate);
    }

    /// <summary>The saved speech clip looped as the box soak streams it (6 s of silence after each, 60 s, 1.2 s of quiet ends a turn): the energy
    /// VAD finds one turn per repetition, each about the clip's speech, and its 0.9 s pause does not split it.</summary>
    [Fact]
    public void Vad_FindsEachRepetitionOfTheSavedClipAsOneTurn()
    {
        float[] clip = DuoUserSpeechFixture.Clip();
        int period = clip.Length + (6 * Rate);
        float[] stream = new float[60 * Rate];
        for (int at = 0; at < stream.Length; at += period)
        {
            clip.AsSpan(0, Math.Min(clip.Length, stream.Length - at)).CopyTo(stream.AsSpan(at));
        }
        DuoLiveTurnSegmenter segmenter = new(DuoLiveTurnMode.Vad, silenceMs: 1200);
        List<DuoLiveSpeech> turns = [];
        for (int at = 0; at < stream.Length; at += 320)
        {
            turns.AddRange(segmenter.Push(stream.AsSpan(at, Math.Min(320, stream.Length - at))));
        }
        if (segmenter.EndTurn() is { } open)
        {
            turns.Add(open);
        }

        Assert.Equal(6, turns.Count);
        Assert.All(turns, t => Assert.InRange(t.Pcm.Length / (double)Rate, 3.0, 4.6));
        Assert.All(turns.Select((t, i) => t.StartSample - (i * (long)period)), offset => Assert.InRange(offset, -0.2 * Rate, 1.0 * Rate));
    }

    /// <summary>Speech longer than the longest turn a conversation takes (600 s) is cut so that, onset padding included, no turn is longer, and
    /// each piece is a turn the conversation accepts; the rest opens the next turn. Both modes.</summary>
    [Theory]
    [InlineData(DuoLiveTurnMode.Vad)]
    [InlineData(DuoLiveTurnMode.Client)]
    public void ALongTurn_IsCutAtTheLimitIncludingThePadding(DuoLiveTurnMode mode)
    {
        long limit = (long)(DuoUserTurn.MaxSeconds * Rate);
        DuoLiveTurnSegmenter segmenter = new(mode);
        List<DuoLiveSpeech> turns = [.. segmenter.Push(Silence(0.5))];
        float[] second = Tone(1.0);
        for (int s = 0; s < 601; s++)
        {
            turns.AddRange(segmenter.Push(second));
        }
        if (segmenter.EndTurn() is { } rest)
        {
            turns.Add(rest);
        }

        Assert.Equal(2, turns.Count);
        Assert.InRange(turns[0].Pcm.Length, limit - 1024, limit);
        Assert.NotNull(DuoUserTurn.FromSpeech(0, turns[0].Pcm));
        Assert.InRange(turns[1].Pcm.Length, 0.5 * Rate, 1.6 * Rate);
    }

    [Fact]
    public void Client_TakesEverythingBetweenMarks()
    {
        DuoLiveTurnSegmenter segmenter = new(DuoLiveTurnMode.Client);
        Assert.Null(segmenter.EndTurn());
        Assert.Empty(segmenter.Push(Silence(0.25)));
        Assert.Empty(segmenter.Push(Tone(0.25)));
        DuoLiveSpeech first = segmenter.EndTurn()!;
        Assert.Equal((0L, Rate / 2), (first.StartSample, first.Pcm.Length));
        segmenter.Push(Tone(0.1));
        DuoLiveSpeech second = segmenter.EndTurn()!;
        Assert.Equal((Rate / 2L, Rate / 10), (second.StartSample, second.Pcm.Length));
        Assert.Equal(Rate * 6L / 10, segmenter.ReceivedSamples);
    }

    private static float[] Silence(double seconds) => new float[(int)(seconds * Rate)];

    /// <summary>A 220 Hz tone at -12 dBFS RMS, well above the energy model's speech level.</summary>
    private static float[] Tone(double seconds) =>
        [.. Enumerable.Range(0, (int)(seconds * Rate)).Select(i => 0.35f * MathF.Sin(2 * MathF.PI * 220 * i / Rate))];
}
