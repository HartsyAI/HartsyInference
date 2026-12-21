namespace HartsyInference.Audio.Sampling;

/// <summary>Picks one code per codebook of a residual-quantized frame: a seeded top-k temperature draw over the codebook's own
/// logits window, then an optional forced code that replaces the draw (upstream depthformers' <c>forced_output</c>, whose
/// sentinel <see cref="UseSample"/> keeps the draw). One sampler per stream, used from one thread.</summary>
/// <remarks>The draw always runs, forced or not, so forcing a frame does not shift the random stream of the frames after it.
/// Temperature zero or a top-k of one is the greedy argmax. The draw is distribution-equal to upstream's Gumbel argmax, not
/// bit-equal; a fixed seed repeats the same codes.</remarks>
public sealed class CodebookSampler
{
    /// <summary>The forced-code sentinel that keeps the sampled code.</summary>
    public const int UseSample = -1;

    private readonly Random _random;

    /// <summary>A sampler whose draws follow <paramref name="seed"/>.</summary>
    public CodebookSampler(int seed)
    {
        Seed = seed;
        _random = new Random(seed);
    }

    /// <summary>The seed the draws follow.</summary>
    public int Seed { get; }

    /// <summary>The code for one codebook: the draw from <paramref name="logits"/> (the codebook's window, already capped), or
    /// <paramref name="forced"/> unless it is <see cref="UseSample"/>.</summary>
    /// <param name="logits">One logit per code of the codebook.</param>
    /// <param name="temperature">Sampling temperature, zero or more.</param>
    /// <param name="topK">Codes kept before the draw, one or more; clipped to the window.</param>
    /// <param name="forced">The code to emit instead of the draw, or <see cref="UseSample"/>.</param>
    public int Pick(ReadOnlySpan<float> logits, float temperature, int topK, int forced = UseSample)
    {
        if (logits.IsEmpty)
            throw new ArgumentException("A codebook has at least one code.", nameof(logits));
        if (!(temperature >= 0f) || float.IsInfinity(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "The temperature is finite and not negative.");
        ArgumentOutOfRangeException.ThrowIfLessThan(topK, 1);
        if (forced != UseSample && (uint)forced >= (uint)logits.Length)
            throw new ArgumentOutOfRangeException(nameof(forced), forced, $"The codebook has {logits.Length} codes.");
        int sampled = temperature == 0f || topK == 1
            ? LogitSampling.ArgMax(logits)
            : LogitSampling.SampleTopK(logits, temperature, Math.Min(topK, logits.Length), _random);
        return forced == UseSample ? sampled : forced;
    }
}
