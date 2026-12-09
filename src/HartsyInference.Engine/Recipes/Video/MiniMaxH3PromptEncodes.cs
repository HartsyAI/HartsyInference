using HartsyInference.Diffusion.Models.TextEncoders;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The video pipeline's text-encode step: the positive states and, under guidance, the unconditional ones, each
/// served from a <see cref="PromptEncodingCache"/> when it can be. The encoder is made resident only around the misses,
/// so a full hit (a repeated request, or a chain segment whose conditioning did not change) uploads no weights.</summary>
internal static class MiniMaxH3PromptEncodes
{
    /// <summary>One encode: its cache key and the call that runs the encoder.</summary>
    internal sealed record Encode(PromptEncodingKey Key, Func<MiniMaxH3TextEncoder.Result> Run);

    /// <summary>Returns the positive and (when <paramref name="negative"/> is set) negative states; the caller owns and
    /// disposes both. Misses run between <paramref name="preload"/> and <paramref name="release"/>, with
    /// <paramref name="sync"/> after the last encode, as the pipeline always did; their results are then cached.</summary>
    internal static (MiniMaxH3TextEncoder.Result Positive, MiniMaxH3TextEncoder.Result? Negative) Resolve(
        PromptEncodingCache cache, Encode positive, Encode? negative, Action preload, Action sync, Action release)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(positive);
        MiniMaxH3TextEncoder.Result? pos = cache.Get(positive.Key);
        MiniMaxH3TextEncoder.Result? neg = negative is null ? null : cache.Get(negative.Key);
        bool encodePositive = pos is null;
        bool encodeNegative = negative is not null && neg is null;
        try
        {
            if (encodePositive || encodeNegative)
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
            }
            return (pos!, neg);
        }
        catch
        {
            pos?.HiddenStates.Dispose();
            neg?.HiddenStates.Dispose();
            throw;
        }
    }
}
