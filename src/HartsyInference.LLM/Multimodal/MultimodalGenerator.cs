using HartsyInference.Core.Configuration;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Multimodal;

/// <summary>End-to-end vision-language generation for Gemma-3 VLMs: encodes an image to a small set of embeddings, splices them into the text token-embedding sequence at the image placeholder, and runs the (already-verified) Gemma-3 text decoder via its embedding-in path (<see cref="GenericTransformer.ForwardEmbeds"/>), greedy-decoding.</summary>
/// <remarks>Gemma-3's √hidden embedding normalizer is baked into the token-embedding lookup ITSELF (HF's <c>Gemma3TextScaledWordEmbedding.forward</c>: <c>super().forward(input_ids) * embed_scale</c>), not applied to the combined text+image sequence afterward — HF's <c>Gemma3Model.forward</c> calls <c>get_input_embeddings()(input_ids)</c> (scaled) THEN <c>inputs_embeds.masked_scatter(image_mask, image_features)</c>, which overwrites the image positions with the RAW (unscaled) vision-projector output. We apply the scale to text tokens via <see cref="GenericTransformer.EmbedLookup"/> and splice the image embeddings in raw, unscaled — matching that exactly. (An earlier version of this class scaled the spliced image embeddings too, based on a mistaken reading of the HF source; for gemma3 specifically — hidden_size=2560, scale≈50.6× — that blew the vision signal's magnitude far outside what the decoder was trained on while leaving text tokens correctly scaled: a plausible root cause for the "vision tower is numerically correct yet the model confidently describes an unrelated scene" hallucination — every other VLM family shares this splice code but has <c>EmbeddingScale == 1.0</c>, so gemma3 is the only family this bug could affect, consistent with it being the only family that failed.)</remarks>
public sealed class MultimodalGenerator
{
    private readonly GgufLanguageModel _text;
    private readonly IVlmImageEncoder _vision;
    private readonly IBackend _backend;
    private readonly LlmPlacement? _placement;

    /// <summary>True when a genuine multi-stage layer-split placement is active.</summary>
    private bool Staged => _placement is not null && !_placement.IsSingle;

    /// <summary><paramref name="placement"/> shards the decoder layers across devices (VRAM pooling), or null keeps the single-backend path byte-identical; splice-style VLMs need no cross-stage copy beyond what <see cref="GenericTransformer.ForwardEmbedsStaged"/> already does, since image tokens ride the same sequence as text tokens (unlike mllama's dedicated cross-attention-states path). When set, <paramref name="backend"/> must be the placement's LAST stage backend.</summary>
    public MultimodalGenerator(GgufLanguageModel text, IVlmImageEncoder vision, IBackend backend, LlmPlacement? placement = null)
    {
        _text = text; _vision = vision; _placement = placement;
        _backend = placement is not null ? placement.LastBackend : backend;
        if (Staged)
            StagedWeightPreload.Preload(text.Transformer, _placement!);
    }

    /// <summary>Builds the family-specific text segments that wrap the image embeddings: tokens before and after the image, which is spliced in between.</summary>
    private (int[] pre, int[] post) BuildPrompt(string question, bool directMuseAnswer)
    {
        if (_vision is MuseGlimmerVisionEncoder)
            return BuildMusePrompt(_text.Template, _text.Tokenizer, question, directMuseAnswer);
        if (_vision.Family == "idefics3")
        {
            // SmolVLM / Idefics3: "<|im_start|>User:<fake_token_around_image><global-img> [image] <fake_token_around_image>{q}<end_of_utterance>\nAssistant:"
            int[] pre = _text.Tokenizer.Encode("<|im_start|>User:<fake_token_around_image><global-img>", addSpecial: true);
            int[] post = _text.Tokenizer.Encode($"<fake_token_around_image>{question}<end_of_utterance>\nAssistant:", addSpecial: true);
            return (pre, post);
        }
        if (_vision.Family == "qwen25vl")
        {
            // Qwen2.5-VL (ChatML): "<|im_start|>user\n<|vision_start|> [image] <|vision_end|>{q}<|im_end|>\n<|im_start|>assistant\n"
            int[] pre = _text.Tokenizer.Encode("<|im_start|>user\n<|vision_start|>", addSpecial: true);
            int[] post = _text.Tokenizer.Encode($"<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n", addSpecial: true);
            return (pre, post);
        }
        if (_vision.Family == "minicpmv")
        {
            // MiniCPM-V (Qwen2 LLM, ChatML): "<|im_start|>user\n<image> [image] </image>\n{q}<|im_end|>\n<|im_start|>assistant\n"
            int[] pre = _text.Tokenizer.Encode("<|im_start|>user\n<image>", addSpecial: true);
            int[] post = _text.Tokenizer.Encode($"</image>\n{question}<|im_end|>\n<|im_start|>assistant\n", addSpecial: true);
            return (pre, post);
        }
        if (_vision.Family == "internvl")
        {
            // InternVL (Qwen2 LLM, ChatML): "<|im_start|>system\n…<|im_end|>\n<|im_start|>user\n<img> [image] </img>\n{q}<|im_end|>\n<|im_start|>assistant\n"
            int[] pre = _text.Tokenizer.Encode(
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<img>", addSpecial: true);
            int[] post = _text.Tokenizer.Encode($"</img>\n{question}<|im_end|>\n<|im_start|>assistant\n", addSpecial: true);
            return (pre, post);
        }
        if (_vision.Family == "llava")
        {
            // LLaVA-1.5 (Vicuna v1): "<bos>{system} USER: [image]\n{q} ASSISTANT:"
            const string sys = "A chat between a curious human and an artificial intelligence assistant. " +
                "The assistant gives helpful, detailed, and polite answers to the human's questions.";
            int[] lpreText = _text.Tokenizer.Encode($"{sys} USER: ", addSpecial: true);
            int[] lpre = _text.Tokenizer.BosId is int lbos ? [lbos, .. lpreText] : lpreText;
            int[] lpost = _text.Tokenizer.Encode($"\n{question} ASSISTANT:", addSpecial: true);
            return (lpre, lpost);
        }
        // Gemma-3: <bos> + "<start_of_turn>user\n\n\n<start_of_image> [image] <end_of_image>\n\n{q}<end_of_turn>\n<start_of_turn>model\n"
        int[] preText = _text.Tokenizer.Encode("<start_of_turn>user\n\n\n<start_of_image>", addSpecial: true);
        int[] g = _text.Tokenizer.BosId is int bos ? [bos, .. preText] : preText;
        int[] gpost = _text.Tokenizer.Encode($"<end_of_image>\n\n{question}<end_of_turn>\n<start_of_turn>model\n", addSpecial: true);
        return (g, gpost);
    }

    /// <summary>Renders the publisher's image placeholder and splits the prompt at its embedding insertion point.</summary>
    internal static (int[] Pre, int[] Post) BuildMusePrompt(IChatTemplate template, ILlmTokenizer tokenizer, string question,
        bool directAnswer = false)
    {
        string source = template.Source ?? throw new InvalidOperationException("Muse Glimmer requires the GGUF chat template.");
        int Token(string literal) => tokenizer.SpecialId(literal)
            ?? throw new InvalidOperationException($"Muse Glimmer vision token {literal} is missing.");
        int marker = Token("<|patch|>");
        JinjaChatTemplate multimodal = new(source, prependBos: true, renderImageBlocks: true);
        ChatMessage user = ChatMessage.User(question) with { Blocks = [new ImageBlock(0), new TextBlock(question)] };
        int[] ids = directAnswer
            ? multimodal.Encode(tokenizer, [user, ChatMessage.Assistant("")], addGenerationPrompt: false)
            : multimodal.Encode(tokenizer, [user], addGenerationPrompt: true);
        if (directAnswer)
        {
            // The template has a reasoning effort level but no off switch. Render its ordinary user-facing
            // assistant header and remove the empty turn's close token to continue straight into the answer.
            int[] header = SpecialLiteralEscaper.EncodeRendered("<|start|>assistant to=user<|message|>", tokenizer);
            if (ids.Length <= header.Length || ids[^1] != Token("<|eot|>")
                || !ids.AsSpan(ids.Length - header.Length - 1, header.Length).SequenceEqual(header))
                throw new InvalidOperationException("Muse Glimmer did not render a user-facing assistant answer header.");
            ids = ids[..^1];
        }
        int offset = Array.IndexOf(ids, marker);
        if (offset < 0 || offset != Array.LastIndexOf(ids, marker))
            throw new InvalidOperationException("Muse Glimmer chat template did not render exactly one image placeholder.");
        return ([.. ids.AsSpan(0, offset), Token("<|image_start|>")],
            [Token("<|image_end|>"), .. ids.AsSpan(offset + 1)]);
    }

    /// <summary>Generates a reply to <paramref name="question"/> about the image given by normalized <paramref name="pixelValues"/> <c>[1, 3, imageSize, imageSize]</c>: builds the family-specific multimodal prompt, splices the image embeddings, and greedy-decodes.</summary>
    public VisionGeneration Generate(Tensor pixelValues, string question, int maxTokens = 64, SamplingOptions? sampling = null)
        => Generate(pixelValues, question, maxTokens, sampling, CancellationToken.None);

    /// <summary>Generates an image reply with cancellation during encoding, prefill, and decoding.</summary>
    public VisionGeneration Generate(Tensor pixelValues, string question, int maxTokens, SamplingOptions? sampling,
        CancellationToken cancel) => Generate(pixelValues, question, maxTokens, sampling, cancel, noThinking: false);

    internal unsafe VisionGeneration Generate(Tensor pixelValues, string question, int maxTokens, SamplingOptions? sampling,
        CancellationToken cancel, bool noThinking)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        // Greedy decode on small quantized VLMs is repetition-prone; default to a light sampler.
        SamplerChain sampler = SamplerChain.FromOptions(sampling ?? new SamplingOptions
        {
            Temperature = 0.4f, TopP = 0.9f, RepetitionPenalty = 1.1f, Seed = 1,
        }, _text.Tokenizer, _text.Config.VocabSize);
        List<int> history = new();
        GenericTransformer model = _text.Transformer;
        int hidden = _text.Config.HiddenSize;

        // 1. Encode the image → [1, tokensPerImage, hidden]. Staged: runs on stage 0's backend — the result is
        // read back host-side below (imgSrc.DataPointer) and spliced into the host embeds buffer, so which
        // backend encodes it doesn't matter for correctness, only for where the one-time D2H sync lands.
        IBackend visionBackend = Staged ? _placement!.Stages[0].Backend : _backend;
        long towerStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        using Tensor imageEmbeds = _vision is MuseGlimmerVisionEncoder museVision
            ? museVision.Encode(visionBackend, pixelValues, cancel) : _vision.Encode(visionBackend, pixelValues);
        cancel.ThrowIfCancellationRequested();
        double towerMs = System.Diagnostics.Stopwatch.GetElapsedTime(towerStarted).TotalMilliseconds;
        int imgTokens = (int)imageEmbeds.Shape[1];
        bool muse = _vision is MuseGlimmerVisionEncoder;
        if (imageEmbeds.Shape[2] != hidden)
            throw new InvalidDataException("The vision projector width does not match the loaded text model.");
        if (muse)
            model.NormalizeEmbeddingRows(imageEmbeds);
        bool dbg = EngineKnobs.VlmDebug.Value;
        if (dbg)
        {
            float* ie = (float*)imageEmbeds.DataPointer;
            long n = imageEmbeds.ElementCount; double sum = 0, max = 0; bool fin = true;
            for (long i = 0; i < n; i++) { float v = ie[i]; sum += v; max = Math.Max(max, Math.Abs(v)); if (!float.IsFinite(v)) fin = false; }
            Console.Error.WriteLine($"[vlm] imageEmbeds: tokens={imgTokens} dim={hidden} mean={sum / n:F4} maxabs={max:F4} finite={fin} first8=[{ie[0]:F3},{ie[1]:F3},{ie[2]:F3},{ie[3]:F3},{ie[4]:F3},{ie[5]:F3},{ie[6]:F3},{ie[7]:F3}]");
        }
        // 2. Tokenize the family-specific prompt segments that wrap the image.
        bool directMuseAnswer = muse && noThinking;
        (int[] pre, int[] post) = BuildPrompt(question, directMuseAnswer);

        // 3. Assemble the input embedding sequence: [pre tokens][image tokens][post tokens]. The prefill's time runs from here and adds the
        // tower's; building and tokenizing the prompt stay outside, as on the text route.
        long prefillStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        int seqLen = pre.Length + imgTokens + post.Length;
        using Tensor embeds = new(new TensorShape(1, seqLen, hidden), DType.F32);
        float* dst = (float*)embeds.DataPointer;

        using (Tensor preEmb = new(new TensorShape(1, pre.Length, hidden), DType.F32))
        {
            model.EmbedLookup(preEmb, pre);   // text tokens carry the √hidden scale
            Buffer.MemoryCopy((void*)preEmb.DataPointer, dst, (long)pre.Length * hidden * 4, (long)pre.Length * hidden * 4);
        }
        // Gemma-3's √hidden embedding normalizer lives INSIDE the token-embedding lookup (EmbedLookup already
        // applied it to the text tokens above) — HF splices image features in via masked_scatter AFTER that
        // lookup, so the image embeddings themselves are never scaled. Copy them in raw.
        long imgOff = (long)pre.Length * hidden;
        float* imgSrc = (float*)imageEmbeds.DataPointer;   // D2H sync on CUDA
        Buffer.MemoryCopy(imgSrc, dst + imgOff, (long)imgTokens * hidden * 4, (long)imgTokens * hidden * 4);
        using (Tensor postEmb = new(new TensorShape(1, post.Length, hidden), DType.F32))
        {
            model.EmbedLookup(postEmb, post);
            long postOff = ((long)pre.Length + imgTokens) * hidden;
            Buffer.MemoryCopy((void*)postEmb.DataPointer, dst + postOff, (long)post.Length * hidden * 4, (long)post.Length * hidden * 4);
        }

        // 4. Prefill on the spliced embeddings, then greedy-decode token by token.
        HashSet<int> stops = new(_text.Tokenizer.StopIds);
        MuseSparkOutputParser? parser = muse ? new(_text.Tokenizer, tools: null, startsInContent: directMuseAnswer) : null;
        if (muse && _text.Tokenizer.SpecialId("<|eom|>") is int intermediateStop)
        {
            if (directMuseAnswer) stops.Add(intermediateStop);
            else stops.Remove(intermediateStop);
        }
        using FixedKvCache cache = new(model.Config.NumLayers, 1, model.Config.NumKvHeads, model.Config.HeadDim, seqLen + maxTokens + 1);
        System.Text.StringBuilder sb = new();

        int token;
        using (Tensor hiddenOut = Forward(model, embeds, seqLen, 0, cache, cancel))
            token = SampleLast(model, hiddenOut, seqLen, sampler, history);
        double prefillMs = towerMs + System.Diagnostics.Stopwatch.GetElapsedTime(prefillStarted).TotalMilliseconds;
        if (dbg) Console.Error.WriteLine($"[vlm] seqLen={seqLen} (pre={pre.Length} img={imgTokens} post={post.Length}) firstToken={token} decode=[{_text.Tokenizer.Decode([token])}]");
        long decodeStarted = System.Diagnostics.Stopwatch.GetTimestamp();

        int pos = seqLen;
        bool stopped = false;
        for (int step = 0; step < maxTokens; step++)
        {
            cancel.ThrowIfCancellationRequested();
            if (stops.Contains(token))
            {
                stopped = true;
                break;
            }
            if (parser is null) sb.Append(_text.Tokenizer.Decode([token]));
            else parser.Push(token, static _ => { });
            history.Add(token);
            if (step + 1 == maxTokens) break;
            using Tensor stepEmb = new(new TensorShape(1, 1, model.Config.HiddenSize), DType.F32);
            model.EmbedLookup(stepEmb, new[] { token });
            using Tensor h = Forward(model, stepEmb, 1, pos, cache, cancel);
            pos++;
            token = SampleLast(model, h, 1, sampler, history);
        }
        cancel.ThrowIfCancellationRequested();
        parser?.Finish(static _ => { });
        return new VisionGeneration(parser?.Result.Content ?? sb.ToString(), StoppedOnToken: stopped)
        {
            Reasoning = parser?.Result.Reasoning,
            PromptTokens = seqLen, Tokens = history.Count, PrefillMilliseconds = prefillMs,
            DecodeMilliseconds = System.Diagnostics.Stopwatch.GetElapsedTime(decodeStarted).TotalMilliseconds,
        };
    }

    /// <summary>The hidden-state forward for one step: staged across the placement (plain embeds handoff, no cross-stage copy beyond the existing host-staged boundary) when sharded, else the plain single-backend path.</summary>
    private Tensor Forward(GenericTransformer model, Tensor embeds, int t, int posStart, IKvCache cache, CancellationToken cancel) =>
        Staged ? model.ForwardEmbedsStaged(_placement!, embeds, t, posStart, cache, cancel: cancel)
            : model.ForwardEmbeds(_backend, embeds, t, posStart, cache, cancel: cancel);

    private int SampleLast(GenericTransformer model, Tensor hidden, int t, SamplerChain sampler, List<int> history)
        => VlmDecodeOps.SampleLast(_backend, model, hidden, t, sampler, history);
}
