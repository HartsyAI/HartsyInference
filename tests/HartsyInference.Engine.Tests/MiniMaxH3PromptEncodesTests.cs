using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Defect 8: the video pipeline re-ran the Qwen3-VL encode, and its weight upload, for every request and every
/// chain segment, even when the prompt and its conditioning had not changed. This is the encode step the video pipeline
/// runs, with the encoder, preload, sync and release replaced by counters.</summary>
public sealed class MiniMaxH3PromptEncodesTests
{
    private sealed class Calls
    {
        public int Positive, Negative, Preload, Sync, Release;
    }

    private static (MiniMaxH3TextEncoder.Result Positive, MiniMaxH3TextEncoder.Result? Negative) Run(
        PromptEncodingCache cache, Calls calls, string prompt, string? negative, float seed = 1f,
        Func<MiniMaxH3TextEncoder.Result>? positiveEncode = null)
    {
        return MiniMaxH3PromptEncodes.Resolve(cache,
            new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key(prompt), positiveEncode ?? (() =>
            {
                calls.Positive++;
                return PromptEncodingCacheTests.Encoded(seed);
            })),
            negative is null ? null : new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key(negative), () =>
            {
                calls.Negative++;
                return PromptEncodingCacheTests.Encoded(seed + 100f);
            }),
            preload: () => calls.Preload++,
            sync: () => calls.Sync++,
            release: () => calls.Release++);
    }

    [Fact]
    public void ARepeatedRequestEncodesOnceAndSkipsTheWeightUpload()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        Run(cache, calls, "a fox", "");
        Run(cache, calls, "a fox", "");

        Assert.Equal(1, calls.Positive);
        Assert.Equal(1, calls.Negative);
        Assert.Equal(1, calls.Preload);
        Assert.Equal(1, calls.Sync);
        Assert.Equal(1, calls.Release);
    }

    [Fact]
    public void AHitReturnsTheSameBitsAsTheFreshEncode()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        (MiniMaxH3TextEncoder.Result fresh, MiniMaxH3TextEncoder.Result? freshNeg) = Run(cache, calls, "a fox", "");
        (MiniMaxH3TextEncoder.Result hit, MiniMaxH3TextEncoder.Result? hitNeg) = Run(cache, calls, "a fox", "", seed: 9f);

        Assert.Equal(fresh.HiddenStates.AsReadOnlySpan<byte>().ToArray(), hit.HiddenStates.AsReadOnlySpan<byte>().ToArray());
        Assert.Equal(freshNeg!.HiddenStates.AsReadOnlySpan<byte>().ToArray(), hitNeg!.HiddenStates.AsReadOnlySpan<byte>().ToArray());
        Assert.Equal(fresh.TagRuns, hit.TagRuns);
        Assert.NotSame(fresh.HiddenStates, hit.HiddenStates);
    }

    [Fact]
    public void APartialHitEncodesOnlyTheMiss()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        Run(cache, calls, "a fox", null);
        (_, MiniMaxH3TextEncoder.Result? negative) = Run(cache, calls, "a fox", "blurry");

        Assert.Equal(1, calls.Positive);
        Assert.Equal(1, calls.Negative);
        Assert.Equal(2, calls.Preload);
        Assert.Equal(2, calls.Release);
        Assert.NotNull(negative);
    }

    [Fact]
    public void AChangedPromptIsEncodedAgain()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        Run(cache, calls, "a fox", null);
        Run(cache, calls, "a cat", null);

        Assert.Equal(2, calls.Positive);
    }

    [Fact]
    public void AFailedEncodeReleasesTheWeightsAndCachesNothing()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        Assert.Throws<InvalidOperationException>(() =>
            Run(cache, calls, "a fox", null, positiveEncode: () => throw new InvalidOperationException("boom")));

        Assert.Equal(1, calls.Preload);
        Assert.Equal(1, calls.Release);
        Assert.Equal(0, cache.Count);
    }
}
