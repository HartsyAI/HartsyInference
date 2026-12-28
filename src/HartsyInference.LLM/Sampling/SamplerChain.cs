using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Sampling;

/// <summary>Ordered pipeline of sampler steps plus a deterministic multinomial draw, built from a <see cref="SamplingOptions"/> and advanced once per generated token.</summary>
public sealed class SamplerChain
{
    // Fixed fallback for the one state xorshift cannot start from.
    private const uint DefaultSeed = 0x9E3779B9u;

    private readonly List<ISamplerStep> _steps;
    private readonly bool _greedy;
    private uint _rngState;
    // One SamplerChain lives for exactly one generation (built fresh per FromOptions call, which Generate calls
    // once per request) and Next runs once per decode step of that SAME generation — sized once, on the first
    // non-greedy token, and reused for every later one instead of a fresh vocab-sized array per token.
    private float[]? _drawProbs;

    private SamplerChain(List<ISamplerStep> steps, bool greedy, ulong seed)
    {
        _steps = steps;
        _greedy = greedy;
        _rngState = StateFor(seed);
    }

    /// <summary>The xorshift32 state a seed starts from. The raw seed cannot be the state: xorshift32 started from a small number (seed 1, 2, 42 ...)
    /// answers its first draws with values near zero, and <see cref="Draw"/> takes the first token in index order whose running probability reaches
    /// the draw, so a draw near zero is always the lowest token id still alive after top-k. Every seeded, non-greedy run then began with that token
    /// whatever the model said (Haru's "I" at frame 0 over a PAD that held 88 %). SplitMix64 spreads every seed, neighbouring ones included, over
    /// the whole 32-bit range; the same seed still gives the same state, so runs repeat.</summary>
    internal static uint StateFor(ulong seed)
    {
        ulong z = unchecked(seed + 0x9E3779B97F4A7C15ul);
        z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBul);
        z ^= z >> 31;
        uint state = (uint)(z ^ (z >> 32));
        // xorshift must never start at zero.
        return state == 0 ? DefaultSeed : state;
    }

    /// <summary>Upper bound on numeric work arrays used by the standard host sampler, excluding logits
    /// and grammar state. Include a full sort when the probability distribution is not known yet.</summary>
    public static long NumericWorkspaceBytes(SamplingOptions options, int vocabSize)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentOutOfRangeException.ThrowIfNegative(vocabSize);
        long row = (long)vocabSize * sizeof(float);
        long bytes = options.Greedy ? 0 : row;
        if (options.PenaltyLastN != 0)
        {
            if (options.RepetitionPenalty != 1) bytes += row;
            if (options.PresencePenalty != 0 || options.FrequencyPenalty != 0) bytes += row;
        }
        if (options.TopK > 0 && options.TopK < vocabSize) bytes += (long)options.TopK * sizeof(float);
        if (options.MinP > 0) bytes += row;
        if (options.TopP < 1)
        {
            // TopPStep stores probabilities and indices for both the full row and the filtered candidates.
            bytes += 4 * row;
            if (vocabSize >= SamplerMath.RadixMinimum) bytes += 3 * row;
        }
        return bytes;
    }

    /// <summary>Builds the ordered chain (JSON grammar, repetition penalty, presence and frequency penalties, temperature, top-k, top-p,
    /// min-p), including only the steps active for the given options; the grammar step goes FIRST as a hard structural constraint (though
    /// order doesn't actually affect correctness here). <paramref name="tokenizer"/>/<paramref name="vocabSize"/> are required only when
    /// <see cref="SamplingOptions.JsonMode"/> or <see cref="SamplingOptions.JsonModeSentinel"/> is set.</summary>
    /// <remarks>Every caller in this repo builds a fresh chain per generation (<c>TextGenerationPipeline.Generate</c>
    /// calls this once per request) and drives it from one thread only. <see cref="TopPStep"/>/<see cref="TopKStep"/>/
    /// <see cref="MinPStep"/> and this chain's own final-draw scratch buffer rely on that: each is sized once and
    /// reused across a generation's decode steps, which is only safe because nothing else is reading or writing
    /// the SAME chain/step instance concurrently. Caching a chain across requests, or sharing one across threads,
    /// would turn that reuse into a data race.</remarks>
    public static SamplerChain FromOptions(SamplingOptions options, ILlmTokenizer? tokenizer = null, int vocabSize = 0)
    {
        if (options is null)
        {
            throw new ArgumentNullException(nameof(options));
        }
        List<ISamplerStep> steps = new List<ISamplerStep>();
        if (options.JsonMode)
        {
            if (tokenizer is null || vocabSize <= 0)
                throw new ArgumentException("JsonMode requires a tokenizer and vocabSize.", nameof(options));
            steps.Add(new JsonGrammarStep(tokenizer, vocabSize));
        }
        else if (!string.IsNullOrEmpty(options.JsonModeSentinel))
        {
            if (tokenizer is null || vocabSize <= 0)
                throw new ArgumentException("JsonModeSentinel requires a tokenizer and vocabSize.", nameof(options));
            steps.Add(new SentinelJsonGrammarStep(tokenizer, vocabSize, options.JsonModeSentinel));
        }
        if (options.RepetitionPenalty != 1.0f)
        {
            steps.Add(new RepetitionPenaltyStep(options.RepetitionPenalty, options.PenaltyLastN));
        }
        if (options.PresencePenalty != 0.0f || options.FrequencyPenalty != 0.0f)
        {
            steps.Add(new CountPenaltyStep(options.PresencePenalty, options.FrequencyPenalty, options.PenaltyLastN));
        }
        if (options.Temperature != 1.0f && options.Temperature > 0.0f)
        {
            steps.Add(new TemperatureStep(options.Temperature));
        }
        if (options.TopK > 0)
        {
            steps.Add(new TopKStep(options.TopK));
        }
        if (options.TopP < 1.0f)
        {
            steps.Add(new TopPStep(options.TopP));
        }
        if (options.MinP > 0.0f)
        {
            steps.Add(new MinPStep(options.MinP));
        }
        return new SamplerChain(steps, options.Greedy, options.Seed);
    }

    /// <summary>Builds a chain from <paramref name="steps"/> in the given order, for a caller whose steps are not all derivable from
    /// <see cref="SamplingOptions"/> (a DRY penalty with a model-specific exempt set). Same draw and RNG as <see cref="FromOptions"/>.</summary>
    public static SamplerChain FromSteps(IEnumerable<ISamplerStep> steps, bool greedy, ulong seed)
    {
        ArgumentNullException.ThrowIfNull(steps);
        return new SamplerChain([.. steps], greedy, seed);
    }

    /// <summary>Selects the next token id: argmax when greedy, otherwise the configured steps are applied and a multinomial draw is taken over the surviving probabilities.</summary>
    public int Next(Span<float> logits, IReadOnlyList<int> history)
    {
        if (logits.Length == 0)
        {
            throw new ArgumentException("Logits span must be non-empty.", nameof(logits));
        }
        // Greedy still runs the logit-adjustment steps (repetition penalty) — it only skips the RANDOM draw at
        // the end. Every step here is a monotonic-or-argmax-preserving transform (temperature scales positively,
        // top-k/top-p/min-p never drop the highest-scoring token), so running them before Argmax is safe and
        // matches llama.cpp/HF: greedy means "no randomness", not "no penalties". Skipping repetition penalty
        // here previously made every greedy decode loop into repeated phrases on small/weak models.
        for (int i = 0; i < _steps.Count; i++)
        {
            _steps[i].Apply(logits, history);
        }
        if (_greedy)
        {
            return Argmax(logits);
        }
        int count = logits.Length;
        if (_drawProbs is null || _drawProbs.Length != count)
        {
            _drawProbs = new float[count];
        }
        float[] probs = _drawProbs;
        SamplerMath.Softmax(logits, probs);
        float sum = SamplerMath.SumSequential(probs.AsSpan(0, count));
        if (sum <= 0.0f)
        {
            return Argmax(logits);
        }
        float r = NextFloat() * sum;
        int drawn = Draw(probs.AsSpan(0, count), r, out int last);
        if (drawn >= 0)
        {
            return drawn;
        }
        // Floating-point drift can leave r just past the accumulated mass; fall back to the last survivor.
        return last >= 0 ? last : Argmax(logits);
    }

    /// <summary>The distribution <see cref="Next"/> draws from, written to <paramref name="probs"/>. The steps are applied to <paramref name="logits"/> in place,
    /// then softmax; when greedy, or when every entry is excluded, the result is a one-hot at the argmax. Consumes no randomness.</summary>
    public void Distribution(Span<float> logits, IReadOnlyList<int> history, Span<float> probs)
    {
        if (logits.Length == 0)
        {
            throw new ArgumentException("Logits span must be non-empty.", nameof(logits));
        }
        if (probs.Length != logits.Length)
        {
            throw new ArgumentException("Probability span must match the logits span.", nameof(probs));
        }
        for (int i = 0; i < _steps.Count; i++)
        {
            _steps[i].Apply(logits, history);
        }
        if (!_greedy)
        {
            SamplerMath.Softmax(logits, probs);
            float sum = SamplerMath.SumSequential(probs);
            if (sum > 0.0f)
            {
                return;
            }
        }
        probs.Clear();
        probs[Argmax(logits)] = 1.0f;
    }

    private static int Argmax(ReadOnlySpan<float> logits) => SamplerMath.ArgMax(logits);

    /// <summary>The first index whose running sum reaches <paramref name="r"/>, or -1 with <paramref name="last"/> set to the last positive entry; blocks of zeros add nothing and are skipped.</summary>
    private static int Draw(ReadOnlySpan<float> probs, float r, out int last)
    {
        int width = Vector<float>.Count;
        float acc = 0.0f;
        last = -1;
        ReadOnlySpan<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(probs);
        int end = vectors.Length * width;
        for (int start = 0; start < end; start += width)
        {
            if (Vector.LessThanOrEqualAll(vectors[start / width], Vector<float>.Zero))
            {
                continue;
            }
            for (int i = start; i < start + width; i++)
            {
                if (probs[i] <= 0.0f)
                {
                    continue;
                }
                last = i;
                acc += probs[i];
                if (r <= acc)
                {
                    return i;
                }
            }
        }
        for (int i = end; i < probs.Length; i++)
        {
            if (probs[i] <= 0.0f)
            {
                continue;
            }
            last = i;
            acc += probs[i];
            if (r <= acc)
            {
                return i;
            }
        }
        return -1;
    }

    private float NextFloat()
    {
        uint state = _rngState;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        _rngState = state;
        // 24 high bits give a uniform float in [0, 1).
        return (state >> 8) * (1.0f / 16777216.0f);
    }
}
