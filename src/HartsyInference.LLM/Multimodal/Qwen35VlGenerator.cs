using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Multimodal;

/// <summary>Vision-language generation on the Qwen3.5-VL SSM backbone (<see cref="Qwen35Model"/>): splices image embeddings into the ChatML prompt, prefills via <see cref="Qwen35Model.ForwardEmbedsLastLogits"/>, then decodes one token at a time; unlike <see cref="MultimodalGenerator"/>'s transformer + external KV cache, the SSM decoder carries its own Gated-DeltaNet state internally, so decode is just repeated single-token <see cref="Qwen35Model.ForwardLastLogits"/> calls with no cache threaded.</summary>
public sealed class Qwen35VlGenerator
{
    private readonly Qwen35Model _model;
    private readonly ILlmTokenizer _tok;
    private readonly Qwen3VlEncoder _vision;
    private readonly IBackend _backend;

    public Qwen35VlGenerator(Qwen35Model model, ILlmTokenizer tok, Qwen3VlEncoder vision, IBackend backend)
    {
        _model = model; _tok = tok; _vision = vision; _backend = backend;
    }

    /// <summary>Tokenizes both sides of the image splice for generation and context planning.</summary>
    public static (int[] Before, int[] After) PromptParts(ILlmTokenizer tokenizer, string question, string turnTail) =>
        (tokenizer.Encode("<|im_start|>user\n<|vision_start|>", addSpecial: true),
            tokenizer.Encode($"<|vision_end|>{question}{turnTail}", addSpecial: true));

    /// <summary>Generates an answer about <paramref name="pixelValues"/>. The image's merged grid is read from those pixels via the Qwen3-VL tower
    /// (<see cref="Qwen3VlEncoder.MergedGrid"/>), never inferred from the token count: a 2×8 grid and a 4×4 grid both hold 16 tokens.</summary>
    public unsafe VisionGeneration Generate(Tensor pixelValues, string question, int maxTokens = 64, SamplingOptions? sampling = null,
        string turnTail = DefaultTurnTail)
    {
        MRopeImageGrid grid = Qwen3VlEncoder.MergedGrid(pixelValues, _vision.PatchSize, _vision.Merge);
        // Greedy decode on small quantized VLMs is repetition-prone; default to a light sampler (matches MultimodalGenerator).
        SamplerChain sampler = SamplerChain.FromOptions(sampling ?? new SamplingOptions
        {
            Temperature = 0.4f, TopP = 0.9f, RepetitionPenalty = 1.1f, Seed = 1,
        }, _tok, _model.VocabSize);
        int hidden = _model.DModel;

        // 1. Encode the image → [1, imgTokens, hidden].
        long towerStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        using Tensor imageEmbeds = _vision.Encode(_backend, pixelValues);
        double towerMs = System.Diagnostics.Stopwatch.GetElapsedTime(towerStarted).TotalMilliseconds;
        int imgTokens = (int)imageEmbeds.Shape[1];
        // 2. Qwen-VL ChatML wrapping (same token layout as qwen25vl):
        //    "<|im_start|>user\n<|vision_start|> [image] <|vision_end|>{q}<|im_end|>\n<|im_start|>assistant\n"
        (int[] pre, int[] post) = PromptParts(_tok, question, turnTail);
        int seqLen = pre.Length + imgTokens + post.Length;
        Logs.Info($"[Qwen35VlGenerator] image grid MRopeImageGrid {{ T = {grid.T}, H = {grid.H}, W = {grid.W}, Tokens = {grid.Tokens} }}; prompt {seqLen} tokens; max new tokens {maxTokens}; reasoning open {ReasoningOpen(turnTail)}.");

        // 3. Assemble the spliced input-embedding sequence [pre][image][post] (host F32). The prefill's time runs from here and adds the
        // tower's; building and tokenizing the prompt stay outside, as on the text route.
        long prefillStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        using Tensor embeds = new(new TensorShape(1, seqLen, hidden), DType.F32);
        float* dst = (float*)embeds.DataPointer;
        using (Tensor preEmb = new(new TensorShape(1, pre.Length, hidden), DType.F32))
        {
            _model.EmbedLookup(preEmb, pre);
            Buffer.MemoryCopy((void*)preEmb.DataPointer, dst, (long)pre.Length * hidden * 4, (long)pre.Length * hidden * 4);
        }
        _backend.Sync();
        float* imgSrc = (float*)imageEmbeds.DataPointer;   // D2H sync on CUDA
        Buffer.MemoryCopy(imgSrc, dst + (long)pre.Length * hidden, (long)imgTokens * hidden * 4, (long)imgTokens * hidden * 4);
        using (Tensor postEmb = new(new TensorShape(1, post.Length, hidden), DType.F32))
        {
            _model.EmbedLookup(postEmb, post);
            long postOff = ((long)pre.Length + imgTokens) * hidden;
            Buffer.MemoryCopy((void*)postEmb.DataPointer, dst + postOff, (long)post.Length * hidden * 4, (long)post.Length * hidden * 4);
        }

        // 4. Prefill on the spliced embeddings, then single-token decode (state carries in the model).
        int[] positions = BuildPositions(seqLen, pre.Length, imgTokens, grid, out int nextPosition);
        (List<int> tokens, bool stopped, double prefillMs, double decodeMs) = Decode(_model, _tok, _backend, embeds, positions, nextPosition, seqLen,
            maxTokens, sampler, CancellationToken.None, prefillStarted, towerMs);
        int? openId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[0]), closeId = _tok.SpecialId(SpecialLiteralEscaper.ReasoningMarkers[1]);
        return new VisionGeneration(string.Concat(tokens.Select(token => PieceText(_tok, token, openId, closeId))), stopped)
        {
            PromptTokens = seqLen, Tokens = tokens.Count, PrefillMilliseconds = prefillMs, DecodeMilliseconds = decodeMs,
        };
    }

    /// <summary>Answers a rendered prompt that holds any number of images. <paramref name="ids"/> carries one
    /// <paramref name="imageTokenId"/> per vision token, filled in order from <paramref name="imageTokens"/> (host F32
    /// <c>[n, hidden]</c> each, the caller's), whose merged grids are <paramref name="grids"/>. The model is reset first.</summary>
    public static VisionGeneration Generate(Qwen35Model model, ILlmTokenizer tokenizer, IBackend backend, int[] ids, int imageTokenId,
        IReadOnlyList<Tensor> imageTokens, ReadOnlySpan<MRopeImageGrid> grids, int maxTokens, SamplerChain sampler, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(ids);
        ArgumentNullException.ThrowIfNull(imageTokens);
        ArgumentNullException.ThrowIfNull(sampler);
        using Tensor embeds = new(new TensorShape(1, ids.Length, model.DModel), DType.F32);
        model.EmbedLookup(embeds, ids);
        VisionTokenSplice.Apply(embeds, ids, imageTokenId, imageTokens);
        int[] positions = MRopePositions.Build(ids, imageTokenId, grids, out int nextPosition);
        (List<int> tokens, bool stopped, double prefillMs, double decodeMs) = Decode(model, tokenizer, backend, embeds, positions, nextPosition,
            ids.Length, maxTokens, sampler, cancel, System.Diagnostics.Stopwatch.GetTimestamp(), 0);
        // Decoded as one run: a character can be split over several tokens.
        return new VisionGeneration(tokenizer.Decode(tokens), stopped)
        {
            PromptTokens = ids.Length, Tokens = tokens.Count, PrefillMilliseconds = prefillMs, DecodeMilliseconds = decodeMs,
        };
    }

    private static (List<int> Tokens, bool StoppedOnToken, double PrefillMs, double DecodeMs) Decode(Qwen35Model model, ILlmTokenizer tok, IBackend backend,
        Tensor embeds, int[] positions, int nextPosition, int seqLen, int maxTokens, SamplerChain sampler, CancellationToken cancel,
        long prefillStarted, double towerMs)
    {
        List<int> history = new();
        HashSet<int> stops = new(tok.StopIds);

        model.ResetState();
        model.ReserveContext(seqLen, 0, backend);
        float[] logits;
        {
            (Tensor cos, Tensor sin) = model.BuildMultimodalRope(positions, seqLen, 0, seqLen);
            using (cos)
            using (sin)
            {
                logits = model.ForwardEmbedsLastLogits(backend, embeds, seqLen, cos, sin, nextPosition);
            }
        }
        int token = sampler.Next(new Span<float>(logits), history);
        double prefillMs = towerMs + System.Diagnostics.Stopwatch.GetElapsedTime(prefillStarted).TotalMilliseconds;
        long decodeStarted = System.Diagnostics.Stopwatch.GetTimestamp();

        for (int step = 0; step < maxTokens && !stops.Contains(token); step++)
        {
            cancel.ThrowIfCancellationRequested();
            history.Add(token);
            logits = model.ForwardLastLogits(backend, new[] { token });
            token = sampler.Next(new Span<float>(logits), history);
        }
        return (history, stops.Contains(token), prefillMs, System.Diagnostics.Stopwatch.GetElapsedTime(decodeStarted).TotalMilliseconds);
    }

    /// <summary>The text of one generated token. The reasoning markers are control tokens in these templates, and <see cref="ILlmTokenizer.Decode"/> drops
    /// control ids, so the closing marker would vanish before the reasoning split sees it. They are written as their literal text, as the text path keeps them.</summary>
    internal static string PieceText(ILlmTokenizer tok, int token, int? openId, int? closeId)
    {
        if (closeId is int c && token == c) return SpecialLiteralEscaper.ReasoningMarkers[1];
        if (openId is int o && token == o) return SpecialLiteralEscaper.ReasoningMarkers[0];
        return tok.Decode(new[] { token });
    }

    /// <summary>The turn tail when no template is loaded: a plain assistant header, no reasoning block.</summary>
    public const string DefaultTurnTail = "<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>True when the turn tail leaves a reasoning block open for the model to write into (a template's <c>&lt;think&gt;</c> prefill
    /// that is not closed in the same tail). The caller then splits the answer at its closing marker.</summary>
    public static bool ReasoningOpen(string turnTail) =>
        turnTail.Contains("<think>", StringComparison.Ordinal) && !turnTail.Contains("</think>", StringComparison.Ordinal);

    /// <summary>Axis-major M-RoPE positions <c>[3 · seqLen]</c> for <c>[pre][image][post]</c>: the image's placeholder run at
    /// <paramref name="imageStart"/> takes <c>(start + t, start + row, start + col)</c> over <paramref name="grid"/>, and the text after it
    /// resumes at <c>start + max(T, H, W)</c>, not at the sequence index. Refuses a grid that does not hold exactly the encoder's tokens.</summary>
    internal static int[] BuildPositions(int seqLen, int imageStart, int imageTokens, MRopeImageGrid grid, out int nextPosition)
    {
        if (grid.Tokens != imageTokens)
            throw new ArgumentException($"The image grid {grid} holds {grid.Tokens} tokens but the encoder returned {imageTokens}.", nameof(grid));
        if (imageStart < 0 || imageStart + imageTokens > seqLen)
            throw new ArgumentOutOfRangeException(nameof(imageStart), "The image run does not fit in the sequence.");
        const int placeholder = -1;
        int[] layout = new int[seqLen];
        for (int i = 0; i < seqLen; i++) layout[i] = i >= imageStart && i < imageStart + imageTokens ? placeholder : 0;
        return MRopePositions.Build(layout, placeholder, [grid], out nextPosition);
    }
}
