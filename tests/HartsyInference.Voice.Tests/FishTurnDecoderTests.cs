using HartsyInference.Voice.Audio;
using HartsyInference.Voice.Turns.Fish;
using Xunit;

namespace HartsyInference.Voice.Tests;

public sealed class FishTurnDecoderTests
{
    [Fact]
    public void WeakOnsetsCombineOnlyAcrossAdjacentWindows()
    {
        FishTurnDecoder decoder = new();
        float[] weak = Scores(FishTurnToken.Taken);
        weak[0] = MathF.Log(2);
        Assert.Equal(FishTurnToken.Silent, decoder.Decode(weak).Decoded);
        decoder.Reset();
        Assert.Equal(FishTurnToken.Silent, decoder.Decode(weak).Decoded);
        FishTurnDecision decision = decoder.Decode(weak);
        Assert.Equal(FishTurnToken.Silent, decision.Raw);
        Assert.Equal(FishTurnToken.Taken, decision.Decoded);
        Assert.Equal(FishTurnToken.Speaking, decoder.Decode(Scores(FishTurnToken.Taken)).Aggregated);
    }

    [Fact]
    public void EagerEndCanResumeAndRearmBeforeConfirmation()
    {
        FishTurnDecoder decoder = new();
        Assert.Equal(FishTurnToken.Silent, decoder.Decode(Scores(FishTurnToken.End)).Decoded);
        decoder.Decode(Scores(FishTurnToken.Taken));
        Assert.Equal(FishTurnToken.EagerEnd, decoder.Decode(Scores(FishTurnToken.EagerEnd)).Decoded);
        Assert.Equal(FishTurnToken.Resumed, decoder.Decode(Scores(FishTurnToken.Speaking)).Decoded);
        Assert.Equal(FishTurnToken.EagerEnd, decoder.Decode(Scores(FishTurnToken.EagerEnd)).Decoded);
        for (int i = 0; i < 2; i++)
        {
            Assert.Equal(FishTurnToken.Silent, decoder.Decode(Scores(FishTurnToken.Silent)).Decoded);
        }
        Assert.Equal(FishTurnToken.End, decoder.Decode(Scores(FishTurnToken.Silent)).Decoded);
    }

    [Fact]
    public void ForcedResetPreservesOpenTurnAndLastBackground()
    {
        FishTurnDecoder decoder = new(0, 1, 2);
        decoder.Decode(Scores(FishTurnToken.ThirdParty));
        Assert.Equal(FishTurnToken.ThirdParty, decoder.Decode(Scores(FishTurnToken.Taken)).ResetPrefix);
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(FishTurnToken.Silent, decoder.Decode(Scores(FishTurnToken.Silent)).Decoded);
        }
        Assert.Equal(FishTurnToken.End, decoder.Decode(Scores(FishTurnToken.Silent)).Decoded);
    }

    [Fact]
    public void PolicyPassesAudioAndContextBoundariesAndInterruptsOnlyOnTakenDuringPlayback()
    {
        FishTurnToken token = FishTurnToken.Silent;
        FishTurnToken? seen = null;
        float[] audio = new float[5120];
        FishInterruptionPolicy policy = new((window, prefix, logits, cancellation) =>
        {
            Assert.Equal(0.5f, window.Samples.Span[20]);
            seen = prefix;
            Scores(token).CopyTo(logits);
        });
        audio[20] = 0.5f;
        VoiceInterruptionWindow chunk = new(Guid.NewGuid(), 0, 5, false, audio);
        for (int i = 0; i < 903; i++)
        {
            Assert.False(policy.ShouldInterrupt(chunk, default));
            Assert.Null(seen);
        }
        token = FishTurnToken.Backchannel;
        Assert.False(policy.ShouldInterrupt(chunk, default));
        Assert.Equal(FishTurnToken.Silent, seen);
        token = FishTurnToken.Taken;
        Assert.True(policy.ShouldInterrupt(chunk, default));
        Assert.Null(seen);
        Assert.True(policy.ShouldInterrupt(chunk, default));
        Assert.False(policy.ShouldInterrupt(chunk with { Reset = true, SpeakingTurn = 0 }, default));
        Assert.True(policy.ShouldInterrupt(chunk with { Reset = true }, default));
    }

    [Fact]
    public void CallerCanKeepSpeakingPastTheHoldoffWithoutANewOnset()
    {
        FishInterruptionPolicy policy = new((window, prefix, logits, cancellation) =>
            Scores(window.FirstSample == 0 ? FishTurnToken.Taken : FishTurnToken.Speaking).CopyTo(logits));
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(policy, ready);
        worker.Start();
        float[] frame = new float[320];
        for (int block = 0; block < 4; block++)
        {
            ready.Reset();
            // The audio worker marks windows inside a 1000 ms holdoff ineligible with -1.
            long start = block < 3 ? -1 : 0;
            for (int i = 0; i < 16; i++)
            {
                worker.Push(frame, 7, start);
            }
            Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
            Assert.Equal(block == 3, worker.TryTake(7, 0));
        }
    }

    [Fact]
    public void PendingIntentDoesNotLeakPastEndResetOrReplyChange()
    {
        FishTurnToken token = FishTurnToken.Taken;
        FishInterruptionPolicy policy = new((window, prefix, logits, cancellation) => Scores(token).CopyTo(logits));
        VoiceInterruptionWindow chunk = new(Guid.NewGuid(), 0, 5, false, new float[5120]);
        Assert.True(policy.ShouldInterrupt(chunk, default));
        token = FishTurnToken.Silent;
        Assert.False(policy.ShouldInterrupt(chunk, default));
        token = FishTurnToken.End;
        Assert.False(policy.ShouldInterrupt(chunk, default));
        token = FishTurnToken.Speaking;
        Assert.False(policy.ShouldInterrupt(chunk, default));
        token = FishTurnToken.Taken;
        Assert.True(policy.ShouldInterrupt(chunk with { Reset = true }, default));
        token = FishTurnToken.Speaking;
        Assert.False(policy.ShouldInterrupt(chunk with { SpeakingTurn = 6 }, default));
        token = FishTurnToken.Taken;
        Assert.True(policy.ShouldInterrupt(chunk with { Reset = true }, default));
        token = FishTurnToken.Speaking;
        Assert.False(policy.ShouldInterrupt(chunk with { Reset = true }, default));
    }

    [Fact]
    public void InvalidScoresCannotBecomeAnInterruption()
    {
        FishTurnDecoder decoder = new();
        Assert.Throws<ArgumentException>(() => decoder.Decode(new float[7]));
        FishInterruptionPolicy policy = new((window, prefix, logits, cancellation) => logits[3] = 100);
        Assert.Throws<ArgumentException>(() => policy.ShouldInterrupt(default, default));
        Assert.Throws<OperationCanceledException>(() => policy.ShouldInterrupt(default, new CancellationToken(true)));
    }

    private static float[] Scores(FishTurnToken token)
    {
        float[] logits = new float[8];
        Array.Fill(logits, -50f);
        logits[(int)token] = 0f;
        return logits;
    }
}
