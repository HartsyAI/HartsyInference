using HartsyInference.Core.Backends;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>Chat generation on a Qwen3-VL dense decoder: prefills a prompt with its vision blocks into a
/// <see cref="Qwen3VlDecodeSession"/>, then decodes one token at a time until the end of the turn or the token limit.</summary>
public sealed class Qwen3VlGenerator(Qwen3VlTextDecoder decoder, ILlmTokenizer tokenizer, IBackend backend)
{
    /// <summary>Generates a reply to <paramref name="promptIds"/> (placeholders already expanded, see <see cref="Qwen3VlPrompt"/>) in a new
    /// session. Null <paramref name="sampling"/> decodes greedily.</summary>
    public Qwen3VlGeneration Generate(int[] promptIds, IReadOnlyList<Qwen3VlVisualFeatures> visuals, int maxTokens,
        SamplingOptions? sampling = null, Action<string>? onDelta = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(promptIds);
        int capacity = promptIds.Length + Math.Max(0, maxTokens) + 1;
        using Qwen3VlDecodeSession session = new(decoder, backend,
            new Qwen3VlSessionOptions(InitialCapacity: capacity, MaxTokens: Math.Max(capacity, decoder.Config.Text.MaxPositionEmbeddings)));
        return Generate(session, promptIds, visuals, maxTokens, sampling, onDelta, cancel);
    }

    /// <summary>Appends <paramref name="promptIds"/> with <paramref name="visuals"/> to <paramref name="session"/> and decodes the reply into it.
    /// The session then holds the prompt and every generated token except the last one selected (the end-of-turn token, or the token
    /// after the limit), so its captured hidden states cover the reply as the model read it.</summary>
    public Qwen3VlGeneration Generate(Qwen3VlDecodeSession session, int[] promptIds, IReadOnlyList<Qwen3VlVisualFeatures> visuals,
        int maxTokens, SamplingOptions? sampling = null, Action<string>? onDelta = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(promptIds);
        if (maxTokens <= 0) return new Qwen3VlGeneration(string.Empty, [], promptIds.Length, HitTokenLimit: true);
        SamplerChain sampler = SamplerChain.FromOptions(sampling ?? SamplingOptions.GreedyPreset, tokenizer,
            decoder.Config.Text.VocabSize);
        HashSet<int> stops = new(tokenizer.StopIds);
        // The turn ends with <|im_end|> whatever the tokenizer source lists as its end of sequence.
        if (tokenizer.SpecialId("<|im_end|>") is int imEnd) stops.Add(imEnd);
        List<int> history = [];
        cancel.ThrowIfCancellationRequested();
        int first = session.ForwardSample(promptIds, visuals, sampler, history, cancel);
        (string text, _, bool hitLimit) = VlmDecodeOps.DecodeLoop(tokenizer, first,
            token => session.ForwardSample([token], [], sampler, history, cancel), stops, maxTokens, history, onDelta, cancel);
        return new Qwen3VlGeneration(text, [.. history], promptIds.Length, hitLimit);
    }
}
