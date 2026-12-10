using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using Xunit;
using PresentedPair = (HartsyInference.Engine.Recipes.Video.MiniMaxH3PromptEncodes.Presented Positive,
    HartsyInference.Engine.Recipes.Video.MiniMaxH3PromptEncodes.Presented? Negative);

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

    private static Tensor Still(float fill)
    {
        Tensor t = new Tensor(new TensorShape(3, 4, 6), DType.F32);
        t.AsSpan<float>().Fill(fill);
        return t;
    }

    private static (MiniMaxH3PromptEncodes.Presented Positive, MiniMaxH3PromptEncodes.Presented? Negative) Present(
        string? negative = "blurry", float visionFill = 0.5f, int blockTokens = 4, KnobProfile? knobs = null,
        long generation = 7)
    {
        return MiniMaxH3PromptEncodes.Present(PromptEncodingKeyTests.FakeTokenizer, "a (red:1.2) fox",
            [MiniMaxH3TextEncoding.Image(blockTokens)], [Still(visionFill)], negative, knobs, generation);
    }

    [Fact]
    public void ThePipelineKeysArePositiveWithConditionsAndNegativeAsPlainText()
    {
        KnobProfile knobs = KnobProfile.Create("ab");
        Assert.True(knobs.TrySet("numerics.sdpaTile", "256", out knobs, out _));
        Tensor vision = Still(0.5f);
        (MiniMaxH3PromptEncodes.Presented positive, MiniMaxH3PromptEncodes.Presented? negative) =
            MiniMaxH3PromptEncodes.Present(PromptEncodingKeyTests.FakeTokenizer, "a (red:1.2) fox",
                [MiniMaxH3TextEncoding.Image(4)], [vision], "blurry", knobs, 7);

        // The positive is the weighted prompt behind its condition, with the vision input, under both knob layers.
        MiniMaxH3TextEncoding.Encoded expectedPositive = MiniMaxH3TextEncoding.Build(PromptEncodingKeyTests.FakeTokenizer,
            "a (red:1.2) fox", [MiniMaxH3TextEncoding.Image(4)]);
        Assert.Equal(PromptEncodingKey.For(expectedPositive, [vision], knobs, 7), positive.Key);
        Assert.Equal(expectedPositive.TokenIds, positive.Presentation.TokenIds);
        Assert.Same(vision, Assert.Single(positive.Vision!));

        // The negative is plain text: no conditions, no vision, same knob layers.
        Assert.NotNull(negative);
        MiniMaxH3TextEncoding.Encoded expectedNegative =
            MiniMaxH3TextEncoding.Build(PromptEncodingKeyTests.FakeTokenizer, "blurry");
        Assert.Equal(PromptEncodingKey.For(expectedNegative, null, knobs, 7), negative!.Key);
        Assert.Equal(expectedNegative.TokenIds, negative.Presentation.TokenIds);
        Assert.Null(negative.Vision);
        Assert.Empty(negative.Presentation.VisionBlockTokenCounts);
    }

    [Fact]
    public void ConditionsAndVisionMoveOnlyThePositiveKey()
    {
        PresentedPair baseline = Present();
        PresentedPair otherPixels = Present(visionFill: 0.75f);
        PresentedPair otherBlock = Present(blockTokens: 6);

        Assert.NotEqual(baseline.Positive.Key, otherPixels.Positive.Key);
        Assert.NotEqual(baseline.Positive.Key, otherBlock.Positive.Key);
        Assert.Equal(baseline.Negative!.Key, otherPixels.Negative!.Key);
        Assert.Equal(baseline.Negative.Key, otherBlock.Negative!.Key);
    }

    [Fact]
    public void BothKnobLayersMoveBothKeys()
    {
        PresentedPair baseline = Present();
        PresentedPair otherGeneration = Present(generation: 8);
        PresentedPair withProfile = Present(knobs: KnobProfile.Create("empty"));

        Assert.NotEqual(baseline.Positive.Key, otherGeneration.Positive.Key);
        Assert.NotEqual(baseline.Negative!.Key, otherGeneration.Negative!.Key);
        Assert.NotEqual(baseline.Positive.Key, withProfile.Positive.Key);
        Assert.NotEqual(baseline.Negative.Key, withProfile.Negative!.Key);
    }

    [Fact]
    public void NoGuidanceMeansNoNegativeAndNoConditionsMeansNoVision()
    {
        (MiniMaxH3PromptEncodes.Presented positive, MiniMaxH3PromptEncodes.Presented? negative) =
            MiniMaxH3PromptEncodes.Present(PromptEncodingKeyTests.FakeTokenizer, "a fox", [], [], null, null, 0);

        Assert.Null(negative);
        Assert.Null(positive.Vision);
        Assert.Equal(PromptEncodingKey.For(MiniMaxH3TextEncoding.Build(PromptEncodingKeyTests.FakeTokenizer, "a fox"),
            null, null, 0), positive.Key);
    }

    [Fact]
    public void AHostWideKnobChangeMakesTheRepeatMiss()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();
        MiniMaxH3PromptEncodes.Encode Encode(MiniMaxH3PromptEncodes.Presented p) =>
            new(p.Key, () =>
            {
                calls.Positive++;
                return PromptEncodingCacheTests.Encoded(1f);
            });
        void RunOnce() =>
            MiniMaxH3PromptEncodes.Resolve(cache, Encode(Present(negative: null, generation: KnobStore.Generation).Positive),
                null, () => calls.Preload++, () => calls.Sync++, () => calls.Release++);

        bool hadOverride = KnobStore.HasOverride(EngineKnobs.SdpaForceTiled);
        bool previous = EngineKnobs.SdpaForceTiled.Value;
        long before = KnobStore.Generation;
        try
        {
            RunOnce();
            // What PUT /settings/engine/vram.sdpaForceTiled does to the live store: the encoder's attention path changes.
            KnobStore.Set(EngineKnobs.SdpaForceTiled, !previous);
            Assert.True(KnobStore.Generation > before);
            RunOnce();
        }
        finally
        {
            if (hadOverride)
            {
                KnobStore.Set(EngineKnobs.SdpaForceTiled, previous);
            }
            else
            {
                KnobStore.Clear(EngineKnobs.SdpaForceTiled);
            }
        }

        Assert.Equal(2, calls.Positive);
        Assert.Equal(2, calls.Preload);
    }

    private static MiniMaxH3PromptEncodes.Encode Ahead(string prompt, Calls calls, float seed = 50f,
        Func<MiniMaxH3TextEncoder.Result>? encode = null) =>
        new(PromptEncodingCacheTests.Key(prompt), encode ?? (() =>
        {
            calls.Positive++;
            return PromptEncodingCacheTests.Encoded(seed);
        }));

    /// <summary>A chain's later prompts run in the first segment's window (one preload, one release) and are only cached; the later
    /// segments then hit without any preload, and get the bytes the encode ahead stored.</summary>
    [Fact]
    public void EncodesAheadShareTheWindowAndLaterLookupsHitTheirBytes()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();
        MiniMaxH3PromptEncodes.Resolve(cache,
            new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key("<image> a fox"), () =>
            {
                calls.Positive++;
                return PromptEncodingCacheTests.Encoded(1f);
            }),
            null, () => calls.Preload++, () => calls.Sync++, () => calls.Release++,
            [Ahead("a fox", calls), Ahead("a fox", calls), Ahead("<end image> a fox", calls, seed: 60f)]);

        Assert.Equal(3, calls.Positive);
        Assert.Equal(1, calls.Preload);
        Assert.Equal(1, calls.Sync);
        Assert.Equal(1, calls.Release);
        Assert.Equal(3, cache.Count);

        (MiniMaxH3TextEncoder.Result later, _) = Run(cache, calls, "a fox", null, seed: 9f);
        Assert.Equal(PromptEncodingCacheTests.Encoded(50f).HiddenStates.AsReadOnlySpan<byte>().ToArray(),
            later.HiddenStates.AsReadOnlySpan<byte>().ToArray());
        Assert.Equal(3, calls.Positive);
        Assert.Equal(1, calls.Preload);
    }

    /// <summary>An encode ahead that is already cached, or is the positive or the negative itself, does not run, and a full hit with
    /// every encode ahead cached makes the encoder resident not at all.</summary>
    [Fact]
    public void AnEncodeAheadRunsOnlyForAMiss()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();
        Run(cache, calls, "a fox", "blurry");
        Run(cache, calls, "a cat", null);
        Assert.Equal(2, calls.Preload);

        MiniMaxH3PromptEncodes.Resolve(cache,
            new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key("a fox"), () => throw new InvalidOperationException()),
            new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key("blurry"), () => throw new InvalidOperationException()),
            () => calls.Preload++, () => calls.Sync++, () => calls.Release++,
            [Ahead("a fox", calls), Ahead("blurry", calls), Ahead("a cat", calls)]);

        Assert.Equal(2, calls.Preload);
        Assert.Equal(2, calls.Release);
        Assert.Equal(2, calls.Positive);
    }

    /// <summary>A failed encode ahead releases the weights once and caches nothing from the window, the positive included.</summary>
    [Fact]
    public void AFailedEncodeAheadReleasesOnceAndCachesNothing()
    {
        PromptEncodingCache cache = new(8, 1 << 20);
        Calls calls = new Calls();

        Assert.Throws<InvalidOperationException>(() => MiniMaxH3PromptEncodes.Resolve(cache,
            new MiniMaxH3PromptEncodes.Encode(PromptEncodingCacheTests.Key("<image> a fox"), () =>
            {
                calls.Positive++;
                return PromptEncodingCacheTests.Encoded(1f);
            }),
            null, () => calls.Preload++, () => calls.Sync++, () => calls.Release++,
            [Ahead("a fox", calls), Ahead("<end image> a fox", calls, encode: () => throw new InvalidOperationException("boom"))]));

        Assert.Equal(1, calls.Preload);
        Assert.Equal(1, calls.Release);
        Assert.Equal(0, calls.Sync);
        Assert.Equal(0, cache.Count);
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
