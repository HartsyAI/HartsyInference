using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Multimodal;

/// <summary>Limits and reporting of a <see cref="SplicedPromptGenerator"/> run.</summary>
/// <param name="MaxNewTokens">The most tokens the reply holds; the run stops there with <see cref="VisionGeneration.StoppedOnToken"/> false.</param>
/// <param name="ProgressEvery">Calls <c>progress</c> after every this many reply tokens; 0 never calls it.</param>
/// <param name="ReserveBytes">Device memory left free beyond the KV cache when the reply is capped to what fits (activations, logits, the
/// runtime's own buffers). Ignored on a backend that does not report its memory.</param>
public sealed record SplicedPromptOptions(int MaxNewTokens, int ProgressEvery = 0, long ReserveBytes = 512L << 20);

/// <summary>Answers a prompt whose image placeholders are replaced by vision-tower features, with plain positions: the prompt ids are embedded,
/// the placeholder rows are overwritten (<see cref="VisionTokenSplice"/>), the sequence is prefilled from those embeddings in one forward, and the
/// reply is decoded token by token. For decoders whose positions are the plain sequence index (no multimodal rope, no cross-attention), which is
/// every <see cref="GenericTransformer"/> VLM that only splices.</summary>
/// <remarks><para>Runs on <see cref="GenericTransformerModel"/>, the adapter the text pipeline uses: it builds the KV cache (F16 where the backend
/// takes it, see <see cref="KvCaches.F16For"/>), runs the embedding prefill (<see cref="PrefillChunk.Embeds"/>) and the single-token steps, and
/// reports the bytes one cached token costs. The cache is allocated once, at the most the run can reach; a reply that would not fit beside the
/// weights on the device is capped to what does, and says so by stopping on the limit.</para>
/// <para>Not used from the text pipeline's loop because that loop starts from token ids and has no embedding prefill; adding one is a shared
/// change the other splicing models could take up in turn. A decoder the graph path accepts (a dense GQA one) is eager here too.</para></remarks>
public sealed class SplicedPromptGenerator
{
    private readonly GenericTransformer _transformer;
    private readonly GenericTransformerModel _model;
    private readonly ILlmTokenizer _tokenizer;
    private readonly IBackend _backend;

    /// <summary>Creates a generator over <paramref name="transformer"/>, which the caller keeps owning.</summary>
    public SplicedPromptGenerator(GenericTransformer transformer, ILlmTokenizer tokenizer, IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(backend);
        _transformer = transformer;
        _tokenizer = tokenizer;
        _backend = backend;
        _model = new GenericTransformerModel(transformer, backend);
    }

    /// <summary>Generates a reply to <paramref name="promptIds"/>, whose <paramref name="imageTokenId"/> rows are filled in order from
    /// <paramref name="imageFeatures"/> (host F32, <c>[n, hidden]</c> or <c>[1, n, hidden]</c> each). Stops at a tokenizer stop id (not returned)
    /// or at <see cref="SplicedPromptOptions.MaxNewTokens"/>.</summary>
    /// <param name="onDelta">Receives each new piece of decoded text once it ends on a whole character; null decodes once at the end.</param>
    /// <param name="progress">Called with the reply's token count every <see cref="SplicedPromptOptions.ProgressEvery"/> tokens.</param>
    /// <exception cref="ArgumentException">The placeholders do not match the features, or the prompt alone fills the model's context.</exception>
    /// <exception cref="InvalidOperationException">The tokenizer has no stop id.</exception>
    /// <exception cref="HartsyInferenceException">The prompt's own KV cache does not fit in the device memory that is free.</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancel"/> fired; text streamed so far was already delivered.</exception>
    public VisionGeneration Generate(int[] promptIds, int imageTokenId, IReadOnlyList<Tensor> imageFeatures, SamplerChain sampler,
        SplicedPromptOptions options, Action<string>? onDelta = null, Action<int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(promptIds);
        ArgumentNullException.ThrowIfNull(imageFeatures);
        ArgumentNullException.ThrowIfNull(sampler);
        ArgumentNullException.ThrowIfNull(options);
        if (_tokenizer.StopIds.Count == 0)
            throw new InvalidOperationException("The tokenizer has no stop id, so no reply could end before the token limit.");
        TransformerConfig config = _transformer.Config;
        int room = config.MaxPositionEmbeddings - promptIds.Length;
        if (room <= 0)
            throw new ArgumentException($"The prompt holds {promptIds.Length} tokens, which fills the model's {config.MaxPositionEmbeddings}-token context.", nameof(promptIds));
        int promptLength = promptIds.Length;
        int maxNew = Math.Min(options.MaxNewTokens, room);
        if (maxNew <= 0) return new VisionGeneration(string.Empty, StoppedOnToken: false) { PromptTokens = promptLength };

        maxNew = CapToWhatFits(promptLength, maxNew, options.ReserveBytes);
        int hidden = config.HiddenSize;
        // The loop stops before it feeds the last reply token back, so the cache never holds more than the prompt and maxNew - 1 steps; the extra
        // position is slack.
        int limit = promptLength + maxNew + 1;
        using ISequenceState state = _model.CreateSequenceState(new SequenceStateOptions(limit));
        long started = Stopwatch.GetTimestamp();
        List<int> history = [];
        int token;
        using (Tensor embeds = new(new TensorShape(1, promptLength, hidden), DType.F32))
        {
            _transformer.EmbedLookup(embeds, promptIds);
            VisionTokenSplice.Apply(embeds, promptIds, imageTokenId, imageFeatures);
            cancel.ThrowIfCancellationRequested();
            using Tensor last = _model.Prefill(new PrefillChunk(promptIds, 0, LastRowOnly: true, Embeds: embeds), state, cancel);
            token = VlmDecodeOps.SampleProjected(_model, last, config.VocabSize, sampler, history);
        }

        double prefillMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        HashSet<int> stops = [.. _tokenizer.StopIds];
        int position = promptLength;
        int step = 0;
        (string text, int tokens, bool hitLimit) = VlmDecodeOps.DecodeLoop(_tokenizer, token, next =>
        {
            using Tensor h = _model.Prefill(new PrefillChunk(new[] { next }, position, LastRowOnly: true), state, cancel);
            position++;
            step++;
            if (options.ProgressEvery > 0 && step % options.ProgressEvery == 0) progress?.Invoke(step);
            return VlmDecodeOps.SampleProjected(_model, h, config.VocabSize, sampler, history);
        }, stops, maxNew, history, onDelta, cancel);
        double decodeMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds - prefillMs;
        return new VisionGeneration(text, StoppedOnToken: !hitLimit)
        {
            PromptTokens = promptLength, Tokens = tokens, PrefillMilliseconds = prefillMs, DecodeMilliseconds = decodeMs,
        };
    }

    /// <summary>Lowers the reply limit to the cache the device can hold beside what it already holds; the limit stands where the backend does not say.
    /// The model's weights must already be resident on the device (preloaded, or loaded by an earlier forward): memory they have not claimed yet reads
    /// as free, and the cap would come out too high.</summary>
    private int CapToWhatFits(int promptLength, int maxNew, long reserveBytes) =>
        CapReply(_backend.TrimMemoryPool, _backend.GetVramInfo, _model.EstimateSequenceBytes(1), promptLength, maxNew, reserveBytes);

    /// <summary>The cap itself, with the device's two answers passed in so a test can supply them.</summary>
    /// <param name="trimPool">Hands the allocator's idle pool back to the driver; called before the free memory is read, because the driver counts
    /// what the pool keeps for reuse as used, and a pool left over from an earlier phase would make a reply look shorter, or the prompt look as if
    /// it did not fit.</param>
    /// <param name="vramInfo">Free and total device memory; a total of zero means the backend does not say.</param>
    internal static int CapReply(Action trimPool, Func<(long FreeBytes, long TotalBytes)> vramInfo, long perToken, int promptLength, int maxNew, long reserveBytes)
    {
        trimPool();
        (long free, long total) = vramInfo();
        if (total <= 0 || perToken <= 0) return maxNew;
        long fits = (free - reserveBytes) / perToken - promptLength - 1;
        if (fits < 1)
            throw new HartsyInferenceException($"The prompt's {promptLength} tokens need {perToken * (promptLength + 2) >> 20} MiB of KV cache, but only {Math.Max(free - reserveBytes, 0) >> 20} MiB of device memory is free beside the weights.");
        if (fits >= maxNew) return maxNew;
        Logs.Warning($"[spliced-prompt] A reply of {maxNew} tokens needs {perToken * (promptLength + maxNew + 1) >> 20} MiB of KV cache; {free >> 20} MiB is free, so the reply is capped at {fits} tokens.");
        return (int)fits;
    }
}
