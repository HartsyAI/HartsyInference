using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes;
using Xunit;
using Condition = HartsyInference.Diffusion.Models.TextEncoders.MiniMaxH3TextEncoding.Condition;

namespace HartsyInference.Engine.Tests;

/// <summary>The prompt-cache key must change whenever anything the text encoder reads changes, so no request can be
/// served another request's states; and it must not change when only object identity does, so a repeat hits.</summary>
public sealed class PromptEncodingKeyTests
{
    /// <summary>A stand-in for the BPE: one id per UTF-16 unit. Real ids are not needed to check what the key covers.</summary>
    internal static IReadOnlyList<int> FakeTokenizer(string text) => text.Select(c => (int)c).ToArray();

    /// <summary>A tokenizer that maps differently, standing in for a changed vocabulary.</summary>
    private static IReadOnlyList<int> OtherTokenizer(string text) => text.Select(c => (int)c + 1).ToArray();

    private static Tensor Rgb(int height, int width, float fill = 0.25f, int poke = -1, int frames = 0)
    {
        TensorShape shape = frames == 0 ? new TensorShape(3, height, width) : new TensorShape(frames, 3, height, width);
        Tensor t = new Tensor(shape, DType.F32);
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = fill + i * 1e-3f;
        }
        if (poke >= 0)
        {
            span[poke] += 1f / 255f;
        }
        return t;
    }

    private static KnobProfile Profile(string id, string value)
    {
        Assert.True(KnobProfile.Create("ab").TrySet(id, value, out KnobProfile updated, out string? error), error);
        return updated;
    }

    /// <summary>One conditioned presentation: a picture, an audio label, then the prompt, with one vision input.</summary>
    private static PromptEncodingKey Baseline(Func<string, IReadOnlyList<int>>? tokenizer = null, string prompt = "a (red:1.2) fox",
        IReadOnlyList<Condition>? conditions = null, Tensor? vision = null, KnobProfile? knobs = null, bool weighted = true,
        long generation = 0)
    {
        conditions ??= [MiniMaxH3TextEncoding.Image(4), MiniMaxH3TextEncoding.Audio()];
        MiniMaxH3TextEncoding.Encoded presentation =
            MiniMaxH3TextEncoding.Build(tokenizer ?? FakeTokenizer, prompt, conditions, weighted);
        return PromptEncodingKey.For(presentation, [vision ?? Rgb(4, 6)], knobs, generation);
    }

    [Fact]
    public void EqualInputsBuiltSeparatelyGiveEqualKeys()
    {
        PromptEncodingKey first = Baseline(knobs: Profile("numerics.sdpaTile", "256"));
        PromptEncodingKey second = Baseline(knobs: Profile("numerics.sdpaTile", "256"));

        Assert.Equal(first, second);
        Assert.Equal(first.GetHashCode(), second.GetHashCode());
    }

    public static TheoryData<string> Mutations() =>
    [
        "prompt text",
        "prompt weight only",
        "weighting off (image presentation)",
        "tokenizer",
        "condition kind",
        "condition order",
        "extra condition",
        "vision block size",
        "vision input one pixel",
        "vision input shape, same bytes",
        "vision input frame stack",
        "vision input dtype",
        "knob profile present",
        "knob profile value",
        "host-wide knob generation",
    ];

    [Theory]
    [MemberData(nameof(Mutations))]
    public void EveryInputTheEncoderReadsChangesTheKey(string mutation)
    {
        PromptEncodingKey baseline = Baseline();
        PromptEncodingKey changed = mutation switch
        {
            "prompt text" => Baseline(prompt: "a (red:1.2) cat"),
            // Same token ids, different per-token weights: only the weights tell these apart.
            "prompt weight only" => Baseline(prompt: "a (red:1.3) fox"),
            "weighting off (image presentation)" => Baseline(weighted: false),
            "tokenizer" => Baseline(tokenizer: OtherTokenizer),
            "condition kind" => Baseline(conditions: [MiniMaxH3TextEncoding.Video(2, 4), MiniMaxH3TextEncoding.Audio()]),
            "condition order" => Baseline(conditions: [MiniMaxH3TextEncoding.Audio(), MiniMaxH3TextEncoding.Image(4)]),
            "extra condition" => Baseline(conditions:
                [MiniMaxH3TextEncoding.Image(4), MiniMaxH3TextEncoding.Audio(), MiniMaxH3TextEncoding.Audio()]),
            "vision block size" => Baseline(conditions: [MiniMaxH3TextEncoding.Image(6), MiniMaxH3TextEncoding.Audio()]),
            "vision input one pixel" => Baseline(vision: Rgb(4, 6, poke: 17)),
            "vision input shape, same bytes" => Baseline(vision: Rgb(6, 4)),
            "vision input frame stack" => Baseline(vision: Rgb(4, 6, frames: 1)),
            "vision input dtype" => Baseline(vision: Rgb(4, 6).CastTo(DType.F16)),
            "knob profile present" => Baseline(knobs: KnobProfile.Create("empty")),
            "knob profile value" => Baseline(knobs: Profile("numerics.sdpaTile", "128")),
            "host-wide knob generation" => Baseline(generation: 1),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        Assert.NotEqual(baseline, changed);
    }

    [Fact]
    public void DifferentKnobValuesGiveDifferentKeys()
    {
        Assert.NotEqual(Baseline(knobs: Profile("numerics.sdpaTile", "256")),
            Baseline(knobs: Profile("numerics.sdpaTile", "128")));
        Assert.NotEqual(Baseline(knobs: Profile("numerics.sdpaTile", "256")),
            Baseline(knobs: Profile("vram.h3ChunkRows", "256")));
    }

    [Fact]
    public void TheWeightOnlyCaseReallyHasEqualTokenIds()
    {
        // Guards the "prompt weight only" row above: if the ids differed, that row would not be testing the weights.
        MiniMaxH3TextEncoding.Encoded a = MiniMaxH3TextEncoding.Build(FakeTokenizer, "a (red:1.2) fox");
        MiniMaxH3TextEncoding.Encoded b = MiniMaxH3TextEncoding.Build(FakeTokenizer, "a (red:1.3) fox");

        Assert.Equal(a.TokenIds, b.TokenIds);
        Assert.NotEqual(a.PromptWeights, b.PromptWeights);
    }
}
