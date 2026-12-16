using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Multimodal;

/// <summary>Limits and reporting of a <see cref="SplicedPromptGenerator"/> run.</summary>
/// <param name="MaxNewTokens">The most tokens the reply holds; the run stops there with <see cref="VisionGeneration.StoppedOnToken"/> false.</param>
/// <param name="InitialCacheTokens">Positions the KV cache starts with beyond the prompt; it doubles as the reply grows, up to the limit.
/// A reply that stops early never pays for the room a long one would need.</param>
/// <param name="ProgressEvery">Calls <c>progress</c> after every this many reply tokens; 0 never calls it.</param>
public sealed record SplicedPromptOptions(int MaxNewTokens, int InitialCacheTokens = 1024, int ProgressEvery = 0);

/// <summary>Answers a prompt whose image placeholders are replaced by vision-tower features, with plain positions: the prompt ids are embedded,
/// the placeholder rows are overwritten (<see cref="VisionTokenSplice"/>), the sequence is prefilled in one forward, and the reply is decoded token
/// by token over a KV cache that grows on demand. For decoders whose positions are the plain sequence index (no multimodal rope, no
/// cross-attention), which is every <see cref="GenericTransformer"/> VLM that only splices.</summary>
/// <remarks>Built for replies of tens of thousands of tokens (a structured-output model such as an image-to-SVG one): the cache starts small and
/// doubles, copied on the device, so a short reply is not charged for the longest one. The run checks <c>cancel</c> before every step.</remarks>
public sealed class SplicedPromptGenerator(GenericTransformer model, ILlmTokenizer tokenizer, IBackend backend)
{
    /// <summary>Generates a reply to <paramref name="promptIds"/>, whose <paramref name="imageTokenId"/> rows are filled in order from
    /// <paramref name="imageFeatures"/> (host F32, <c>[n, hidden]</c> or <c>[1, n, hidden]</c> each). Stops at a tokenizer stop id (not returned)
    /// or at <see cref="SplicedPromptOptions.MaxNewTokens"/>.</summary>
    /// <param name="onDelta">Receives each new piece of decoded text once it ends on a whole character; null decodes once at the end.</param>
    /// <param name="progress">Called with the reply's token count every <see cref="SplicedPromptOptions.ProgressEvery"/> tokens.</param>
    /// <exception cref="ArgumentException">The placeholders do not match the features, or the prompt alone fills the model's context.</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancel"/> fired; text streamed so far was already delivered.</exception>
    public VisionGeneration Generate(int[] promptIds, int imageTokenId, IReadOnlyList<Tensor> imageFeatures, SamplerChain sampler,
        SplicedPromptOptions options, Action<string>? onDelta = null, Action<int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(promptIds);
        ArgumentNullException.ThrowIfNull(imageFeatures);
        ArgumentNullException.ThrowIfNull(sampler);
        TransformerConfig config = model.Config;
        int room = config.MaxPositionEmbeddings - promptIds.Length;
        if (room <= 0)
            throw new ArgumentException($"The prompt holds {promptIds.Length} tokens, which fills the model's {config.MaxPositionEmbeddings}-token context.", nameof(promptIds));
        int maxNew = Math.Min(options.MaxNewTokens, room);
        if (maxNew <= 0) return new VisionGeneration(string.Empty, StoppedOnToken: false) { PromptTokens = promptIds.Length };

        int hidden = config.HiddenSize;
        int promptLength = promptIds.Length;
        int limit = promptLength + maxNew + 1;
        FixedKvCache kv = new(config.NumLayers, 1, config.NumKvHeads, config.HeadDim, Math.Min(limit, promptLength + Math.Max(1, options.InitialCacheTokens)));
        try
        {
            long prefillStarted = Stopwatch.GetTimestamp();
            List<int> history = [];
            int token;
            using (Tensor embeds = new(new TensorShape(1, promptLength, hidden), DType.F32))
            {
                model.EmbedLookup(embeds, promptIds);
                VisionTokenSplice.Apply(embeds, promptIds, imageTokenId, imageFeatures);
                cancel.ThrowIfCancellationRequested();
                using Tensor hiddenOut = model.ForwardEmbeds(backend, embeds, promptLength, 0, kv, cancel: cancel);
                token = VlmDecodeOps.SampleLast(backend, model, hiddenOut, promptLength, sampler, history);
            }
            double prefillMs = Stopwatch.GetElapsedTime(prefillStarted).TotalMilliseconds;

            HashSet<int> stops = new(tokenizer.StopIds);
            int position = promptLength;
            int step = 0;
            (string text, int tokens, bool hitLimit) = VlmDecodeOps.DecodeLoop(tokenizer, token, next =>
            {
                if (position + 1 > kv.Capacity)
                {
                    FixedKvCache bigger = kv.CopyWithCapacity(Math.Min(limit, Math.Max(position + 1, kv.Capacity * 2)));
                    backend.Sync();   // the copy is queued on the device; the old buffers must outlive it
                    kv.Dispose();
                    kv = bigger;
                }
                using Tensor stepEmbeds = new(new TensorShape(1, 1, hidden), DType.F32);
                model.EmbedLookup(stepEmbeds, [next]);
                using Tensor h = model.ForwardEmbeds(backend, stepEmbeds, 1, position, kv, cancel: cancel);
                position++;
                step++;
                if (options.ProgressEvery > 0 && step % options.ProgressEvery == 0) progress?.Invoke(step);
                return VlmDecodeOps.SampleLast(backend, model, h, 1, sampler, history);
            }, stops, maxNew, history, onDelta, cancel);
            double decodeMs = Stopwatch.GetElapsedTime(prefillStarted).TotalMilliseconds - prefillMs;
            return new VisionGeneration(text, StoppedOnToken: !hitLimit)
            {
                PromptTokens = promptLength, Tokens = tokens, PrefillMilliseconds = prefillMs, DecodeMilliseconds = decodeMs,
            };
        }
        finally
        {
            kv.Dispose();
        }
    }
}
