using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The video pipeline's text-encode step: the positive states and, under guidance, the unconditional ones, each
/// served from a <see cref="PromptEncodingCache"/> when it can be. The encoder is made resident only around the misses,
/// so a full hit (a repeated request, or a chain segment whose conditioning did not change) uploads no weights.</summary>
internal static class MiniMaxH3PromptEncodes
{
    /// <summary>One encode: its cache key and the call that runs the encoder.</summary>
    internal sealed record Encode(PromptEncodingKey Key, Func<MiniMaxH3TextEncoder.Result> Run);

    /// <summary>One prompt as the encoder will receive it, and the key those exact inputs map to.</summary>
    internal sealed record Presented(MiniMaxH3TextEncoding.Encoded Presentation, IReadOnlyList<Tensor>? Vision,
        PromptEncodingKey Key);

    /// <summary>The video pipeline's presentations and keys. The positive carries the conditions and vision inputs; the
    /// negative (when <paramref name="negativeText"/> is set) is plain text with no conditions or vision, as the
    /// unconditional branch has always been. Both keys take the request profile and the host-wide knob generation.
    /// The pipeline encodes exactly <see cref="Presented.Presentation"/> with <see cref="Presented.Vision"/>, so the key
    /// and the encode cannot disagree.</summary>
    internal static (Presented Positive, Presented? Negative) Present(Func<string, IReadOnlyList<int>> encodeText,
        string prompt, IReadOnlyList<MiniMaxH3TextEncoding.Condition> conditions, IReadOnlyList<Tensor> visionInputs,
        string? negativeText, KnobProfile? knobs, long knobGeneration)
    {
        IReadOnlyList<Tensor>? vision = visionInputs.Count == 0 ? null : visionInputs;
        MiniMaxH3TextEncoding.Encoded positive =
            MiniMaxH3TextEncoding.Build(encodeText, prompt, conditions.Count == 0 ? null : conditions);
        Presented positivePresented =
            new Presented(positive, vision, PromptEncodingKey.For(positive, vision, knobs, knobGeneration));
        if (negativeText is null)
        {
            return (positivePresented, null);
        }
        MiniMaxH3TextEncoding.Encoded negative = MiniMaxH3TextEncoding.Build(encodeText, negativeText);
        return (positivePresented,
            new Presented(negative, null, PromptEncodingKey.For(negative, null, knobs, knobGeneration)));
    }

    /// <summary>Returns the positive and (when <paramref name="negative"/> is set) negative states; the caller owns and
    /// disposes both. Misses run between <paramref name="preload"/> and <paramref name="release"/>, with
    /// <paramref name="sync"/> after the last encode, as the pipeline always did; their results are then cached.</summary>
    /// <param name="ahead">Encodes a later caller will look up (a chain's later segments): each one not already cached,
    /// and not the positive or negative itself, runs in the same window after them and is only cached, so the later
    /// lookup hits without making the encoder resident again. Nothing is cached when any encode in the window fails.</param>
    internal static (MiniMaxH3TextEncoder.Result Positive, MiniMaxH3TextEncoder.Result? Negative) Resolve(
        PromptEncodingCache cache, Encode positive, Encode? negative, Action preload, Action sync, Action release,
        IReadOnlyList<Encode>? ahead = null)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(positive);
        MiniMaxH3TextEncoder.Result? pos = cache.Get(positive.Key);
        MiniMaxH3TextEncoder.Result? neg = negative is null ? null : cache.Get(negative.Key);
        bool encodePositive = pos is null;
        bool encodeNegative = negative is not null && neg is null;
        List<Encode> missingAhead = [];
        foreach (Encode later in ahead ?? [])
        {
            if (!later.Key.Equals(positive.Key) && !later.Key.Equals(negative?.Key) && !cache.Contains(later.Key)
                && !missingAhead.Exists(seen => seen.Key.Equals(later.Key)))
            {
                missingAhead.Add(later);
            }
        }
        List<MiniMaxH3TextEncoder.Result> aheadResults = new List<MiniMaxH3TextEncoder.Result>(missingAhead.Count);
        try
        {
            if (encodePositive || encodeNegative || missingAhead.Count > 0)
            {
                preload();
                try
                {
                    if (encodePositive)
                    {
                        pos = positive.Run();
                    }
                    if (encodeNegative)
                    {
                        neg = negative!.Run();
                    }
                    foreach (Encode later in missingAhead)
                    {
                        aheadResults.Add(later.Run());
                    }
                    sync();
                }
                finally
                {
                    release();
                }
                if (encodePositive)
                {
                    cache.Put(positive.Key, pos!);
                }
                if (encodeNegative)
                {
                    cache.Put(negative!.Key, neg!);
                }
                // Last, so they are the most recently used: the next segments read them before anything else.
                for (int i = 0; i < aheadResults.Count; i++)
                {
                    cache.Put(missingAhead[i].Key, aheadResults[i]);
                }
            }
            return (pos!, neg);
        }
        catch
        {
            pos?.HiddenStates.Dispose();
            neg?.HiddenStates.Dispose();
            throw;
        }
        finally
        {
            foreach (MiniMaxH3TextEncoder.Result result in aheadResults)
            {
                result.HiddenStates.Dispose();
            }
        }
    }
}
