using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.DeepseekOcr;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.DeepseekOcr;

/// <summary>The DeepSeek-OCR-family config, key and prompt handling, and the generic spliced-prompt generator it decodes with.</summary>
public sealed unsafe class DeepseekOcrDecoderTests
{
    // The relevant part of baidu/Unlimited-SVG's config.json at cc45db73.
    private const string RealConfig = """
        {
          "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"],
          "model_type": "deepseek_vl_v2",
          "language_config": {
            "bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": 1, "hidden_size": 1280, "intermediate_size": 6848,
            "kv_lora_rank": null, "max_position_embeddings": 32768, "moe_intermediate_size": 896, "n_group": 1,
            "n_routed_experts": 64, "n_shared_experts": 2, "num_attention_heads": 10, "num_experts_per_tok": 6,
            "num_hidden_layers": 12, "num_key_value_heads": 10, "topk_group": 1, "topk_method": "greedy", "use_mla": false,
            "vocab_size": 129280
          },
          "projector_config": { "input_dim": 2048, "model_type": "mlp_projector", "n_embed": 1280, "projector_type": "linear" }
        }
        """;

    private static JsonElement Parse(string json) => JsonDocument.Parse(json).RootElement.Clone();

    [Fact]
    public void Config_ReadsTheDecoderAndTheProjectorWidth()
    {
        DeepseekOcrConfig config = DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig));
        TransformerConfig t = config.Text;
        Assert.Equal((1280, 12, 10, 10, 128, 6848, 129280), (t.HiddenSize, t.NumLayers, t.NumHeads, t.NumKvHeads, t.HeadDim, t.IntermediateSize, t.VocabSize));
        Assert.Equal(10000f, t.RopeTheta);
        Assert.Equal(1e-6f, t.RmsNormEps);
        Assert.False(t.TieWordEmbeddings);
        MoeConfig moe = t.Moe!;
        Assert.Equal((64, 6, 896, 1792, 1), (moe.NumExperts, moe.NumExpertsPerTok, moe.MoeIntermediateSize, moe.SharedExpertIntermediateSize, moe.FirstDenseLayers));
        Assert.False(moe.NormTopKProb);
        Assert.Equal(MoeScoring.Softmax, moe.Scoring);
        Assert.Equal(1f, moe.RoutedScalingFactor);
        Assert.Equal(2048, config.ProjectorInputDim);
    }

    [Fact]
    public void Config_RefusesLayoutsTheDecoderDoesNotRun()
    {
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"use_mla\": false", "\"use_mla\": true"))));
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"greedy\"", "\"group_limited_greedy\""))));
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"n_group\": 1", "\"n_group\": 8"))));
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"use_mla\"", "\"rope_scaling\": {\"type\": \"linear\", \"factor\": 2.0}, \"use_mla\""))));
        // An absent use_mla means true upstream.
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"use_mla\": false,", string.Empty))));
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"use_mla\"", "\"hidden_act\": \"gelu\", \"use_mla\""))));
        Assert.Throws<HartsyInferenceException>(() => DeepseekOcrConfig.FromHuggingFace(Parse(RealConfig.Replace("\"use_mla\"", "\"attention_bias\": true, \"use_mla\""))));
    }

    [Fact]
    public void Matches_NeedsTheModelTypeAndTheArchitecture()
    {
        Assert.True(DeepseekOcrConfig.Matches(Parse(RealConfig)));
        Assert.False(DeepseekOcrConfig.Matches(Parse(RealConfig.Replace("deepseek_vl_v2", "qwen3"))));
        Assert.False(DeepseekOcrConfig.Matches(Parse(RealConfig.Replace("DeepseekOCRForCausalLM", "SomethingElse"))));
        Assert.False(DeepseekOcrConfig.Matches(Parse("{}")));
    }

    [Fact]
    public void Keys_RenameSharedExpertsAndKeepOnlyTheDecoder()
    {
        Assert.Equal("model.layers.3.mlp.shared_expert.gate_proj.weight", DeepseekOcrDecoder.Rename("model.layers.3.mlp.shared_experts.gate_proj.weight"));
        Assert.Equal("model.layers.3.mlp.experts.7.up_proj.weight", DeepseekOcrDecoder.Rename("model.layers.3.mlp.experts.7.up_proj.weight"));
        foreach (string key in new[] { "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight", "model.layers.0.self_attn.q_proj.weight" })
            Assert.True(DeepseekOcrDecoder.IsDecoderKey(key), key);
        foreach (string key in new[] { "model.sam_model.blocks.0.attn.qkv.weight", "model.vision_model.transformer.layers.0.mlp.fc1.weight",
                     "model.projector.layers.weight", "model.image_newline", "model.view_seperator" })
            Assert.False(DeepseekOcrDecoder.IsDecoderKey(key), key);
    }

    private sealed class Tok(params int[] stops) : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => [.. text.Select(c => 100 + c)];
        public int[] EncodeOrdinary(string text) => Encode(text, false);
        public string Decode(IReadOnlyList<int> ids) => Letters(ids);
        public int? SpecialId(string token) => token == DeepseekOcrPrompt.BosLiteral ? 0 : null;
        public int? BosId => 0;
        public int? EosId => 1;
        public IReadOnlyList<int> StopIds => stops.Length == 0 ? [99] : stops;
        public string? BosToken => DeepseekOcrPrompt.BosLiteral;
        public string? EosToken => DeepseekOcrPrompt.EosLiteral;
    }

    private static string Letters(IEnumerable<int> ids) => string.Concat(ids.Select(i => (char)('a' + i)));

    [Fact]
    public void Prompt_PutsBosThenTheImageRowsThenTheTextAfterTheMarker()
    {
        int[] ids = DeepseekOcrPrompt.Build(new Tok(), "<image> SVG:", imageTokenId: 7, placeholders: 3);
        Assert.Equal([0, 7, 7, 7, .. " SVG:".Select(c => 100 + c)], ids);
        int[] before = DeepseekOcrPrompt.Build(new Tok(), "Q<image>", 7, 2);
        Assert.Equal([0, 100 + 'Q', 7, 7], before);
        Assert.Throws<ArgumentException>(() => DeepseekOcrPrompt.Build(new Tok(), "no marker", 7, 2));
        Assert.Throws<ArgumentException>(() => DeepseekOcrPrompt.Build(new Tok(), "<image><image>", 7, 2));
    }

    // ---- SplicedPromptGenerator on a tiny dense decoder ----

    private const int Hidden = 16, Vocab = 24, ImageId = 22;

    private static float[] Random(Random rng, int n) => [.. Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * 0.4))];

    private static Tensor T(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static GenericTransformer Tiny(int seed)
    {
        TransformerConfig c = new()
        {
            HiddenSize = Hidden, NumLayers = 2, NumHeads = 4, NumKvHeads = 4, HeadDim = 4, IntermediateSize = 32, VocabSize = Vocab,
            MaxPositionEmbeddings = 256, TieWordEmbeddings = false,
        };
        Random rng = new(seed);
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = T(Random(rng, Vocab * Hidden), Vocab, Hidden),
            ["model.norm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden),
            ["lm_head.weight"] = T(Random(rng, Vocab * Hidden), Vocab, Hidden),
        };
        for (int l = 0; l < c.NumLayers; l++)
        {
            string p = $"model.layers.{l}";
            w[$"{p}.input_layernorm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden);
            w[$"{p}.post_attention_layernorm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden);
            foreach (string name in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
                w[$"{p}.self_attn.{name}.weight"] = T(Random(rng, Hidden * Hidden), Hidden, Hidden);
            w[$"{p}.mlp.gate_proj.weight"] = T(Random(rng, 32 * Hidden), 32, Hidden);
            w[$"{p}.mlp.up_proj.weight"] = T(Random(rng, 32 * Hidden), 32, Hidden);
            w[$"{p}.mlp.down_proj.weight"] = T(Random(rng, Hidden * 32), Hidden, 32);
        }
        GenericTransformer model = new(c);
        model.LoadWeights(w, "model", "lm_head.weight");
        return model;
    }

    /// <summary>The reply a model gives by running the whole sequence from scratch every step: no cache growth, no spliced state to get wrong.</summary>
    private static int[] Recompute(GenericTransformer model, CpuBackend backend, int[] prompt, Tensor features, int steps, int stop)
    {
        List<int> ids = [.. prompt];
        List<int> reply = [];
        for (int s = 0; s < steps; s++)
        {
            using Tensor embeds = new(new TensorShape(1, ids.Count, Hidden), DType.F32);
            model.EmbedLookup(embeds, [.. ids]);
            // Only the prompt rows carry placeholders; a reply token that happens to equal the placeholder id is a plain token.
            using (Tensor promptEmbeds = new(new TensorShape(1, prompt.Length, Hidden), DType.F32))
            {
                model.EmbedLookup(promptEmbeds, prompt);
                HartsyInference.ModelAssets.Tokenizers.VisionTokenSplice.Apply(promptEmbeds, prompt, ImageId, [features]);
                Buffer.MemoryCopy((void*)promptEmbeds.DataPointer, (void*)embeds.DataPointer, (long)prompt.Length * Hidden * 4, (long)prompt.Length * Hidden * 4);
            }
            using FixedKvCache cache = new(model.Config.NumLayers, 1, model.Config.NumKvHeads, model.Config.HeadDim, ids.Count + 1);
            using Tensor hidden = model.ForwardEmbeds(backend, embeds, ids.Count, 0, cache);
            using Tensor last = new(new TensorShape(1, 1, Hidden), DType.F32);
            Buffer.MemoryCopy((float*)hidden.DataPointer + (long)(ids.Count - 1) * Hidden, (void*)last.DataPointer, Hidden * 4, Hidden * 4);
            using Tensor logits = model.ProjectLogits(backend, last, 1);
            ReadOnlySpan<float> l = new((void*)logits.DataPointer, Vocab);
            int best = 0;
            for (int i = 1; i < l.Length; i++) if (l[i] > l[best]) best = i;
            if (best == stop) break;
            reply.Add(best);
            ids.Add(best);
        }
        return [.. reply];
    }

    private static readonly int[] Prompt = [0, 3, ImageId, ImageId, ImageId, ImageId, 5, 9];

    private static VisionGeneration Run(GenericTransformer model, CpuBackend backend, Tok tok, Tensor features, int maxNew, Action<string>? onDelta = null,
        CancellationToken cancel = default, int[]? prompt = null) =>
        new SplicedPromptGenerator(model, tok, backend).Generate(prompt ?? Prompt, ImageId, [features], SamplerChain.FromOptions(SamplingOptions.GreedyPreset),
            new SplicedPromptOptions(maxNew), onDelta, null, cancel);

    [Fact]
    public void SplicedPrompt_MatchesAFullRecomputeOverALongReply()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(11);
        using Tensor features = T(Random(new Random(5), 4 * Hidden), 4, Hidden);

        VisionGeneration g = Run(model, backend, new Tok(), features, 40);

        Assert.Equal(40, g.Tokens);
        Assert.False(g.StoppedOnToken);
        Assert.Equal(Prompt.Length, g.PromptTokens);
        Assert.Equal(Letters(Recompute(model, backend, Prompt, features, 40, stop: 99)), g.Text);
    }

    [Fact]
    public void SplicedPrompt_StopsAtAStopIdItReaches_AndDoesNotReturnIt()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(11);
        using Tensor features = T(Random(new Random(5), 4 * Hidden), 4, Hidden);
        int[] free = Recompute(model, backend, Prompt, features, 12, stop: 99);
        int stopId = free[6];
        int firstAt = Array.IndexOf(free, stopId);

        VisionGeneration g = Run(model, backend, new Tok(stopId), features, 40);

        Assert.True(g.StoppedOnToken);
        Assert.Equal(firstAt, g.Tokens);
        Assert.Equal(Letters(free.Take(firstAt)), g.Text);
    }

    [Fact]
    public void SplicedPrompt_StreamsTheSameTextItReturns()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(11);
        using Tensor features = T(Random(new Random(5), 4 * Hidden), 4, Hidden);
        List<string> deltas = [];

        VisionGeneration g = Run(model, backend, new Tok(), features, 15, deltas.Add);

        Assert.True(deltas.Count > 1);
        Assert.Equal(g.Text, string.Concat(deltas));
    }

    [Fact]
    public void SplicedPrompt_StopsWhenCancelled_AfterDeliveringWhatItHad()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(11);
        using Tensor features = T(Random(new Random(5), 4 * Hidden), 4, Hidden);
        using CancellationTokenSource source = new();
        List<string> deltas = [];

        Assert.Throws<OperationCanceledException>(() => Run(model, backend, new Tok(), features, 40, d =>
        {
            deltas.Add(d);
            if (deltas.Count == 3) source.Cancel();
        }, source.Token));

        Assert.Equal(3, deltas.Count);
    }

    [Fact]
    public void SplicedPrompt_ClampsTheReplyToTheModelsContext_AndRefusesAPromptThatFillsIt()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(12);   // 256 positions
        using Tensor features = T(Random(new Random(6), 4 * Hidden), 4, Hidden);
        int[] longPrompt = [0, ImageId, ImageId, ImageId, ImageId, .. Enumerable.Repeat(3, 246)];   // 251 rows

        VisionGeneration g = Run(model, backend, new Tok(), features, 100, prompt: longPrompt);

        Assert.Equal(251, g.PromptTokens);
        Assert.Equal(5, g.Tokens);
        Assert.False(g.StoppedOnToken);
        Assert.Throws<ArgumentException>(() => Run(model, backend, new Tok(), features, 10, prompt: [.. longPrompt, .. Enumerable.Repeat(3, 5)]));
    }

    /// <summary>A device whose free memory reads low until its idle pool is trimmed, as a driver's does.</summary>
    private sealed class FakeDevice(long freeBeforeTrim, long freeAfterTrim)
    {
        private bool _trimmed;
        public int Trims { get; private set; }
        public void Trim() { Trims++; _trimmed = true; }
        public (long, long) Info() => (_trimmed ? freeAfterTrim : freeBeforeTrim, 1L << 40);
    }

    [Fact]
    public void ReplyCap_ReadsTheFreeMemoryAfterTheIdlePoolIsHandedBack()
    {
        FakeDevice device = new(freeBeforeTrim: 0, freeAfterTrim: 1000 * (8 + 1 + 6));   // 1000 bytes a token: the prompt, the slack position, 6 reply tokens
        int cap = SplicedPromptGenerator.CapReply(device.Trim, device.Info, perToken: 1000, promptLength: 8, maxNew: 40, reserveBytes: 0);
        Assert.Equal(6, cap);
        Assert.Equal(1, device.Trims);
    }

    [Fact]
    public void ReplyCap_KeepsTheLimitThatFits_AndTheOneForABackendThatSaysNothing()
    {
        FakeDevice roomy = new(1 << 30, 1 << 30);
        Assert.Equal(40, SplicedPromptGenerator.CapReply(roomy.Trim, roomy.Info, 1000, 8, 40, 0));
        Assert.Equal(40, SplicedPromptGenerator.CapReply(() => { }, () => (0, 0), 1000, 8, 40, 0));
        Assert.Equal(40, SplicedPromptGenerator.CapReply(() => { }, () => (5, 100), 0, 8, 40, 0));
    }

    [Fact]
    public void ReplyCap_RefusesAPromptWhoseCacheDoesNotFitEvenAfterTheTrim()
    {
        FakeDevice device = new(freeBeforeTrim: 1 << 30, freeAfterTrim: 64);
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(
            () => SplicedPromptGenerator.CapReply(device.Trim, device.Info, 1000, 8, 40, 0));
        Assert.Contains("KV cache", error.Message);
        Assert.Equal(1, device.Trims);
    }

    [Fact]
    public void SplicedPrompt_OnABackendThatReportsNoMemory_KeepsTheRequestedLimit()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(12);
        using Tensor features = T(Random(new Random(6), 4 * Hidden), 4, Hidden);
        Assert.Equal(40, Run(model, backend, new Tok(), features, 40).Tokens);
    }

    [Fact]
    public void SplicedPrompt_RefusesMismatchedPlaceholders_AndATokenizerWithoutStopIds()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(12);
        using Tensor features = T(Random(new Random(6), 4 * Hidden), 4, Hidden);

        Assert.Throws<ArgumentException>(() => Run(model, backend, new Tok(), features, 3, prompt: [0, ImageId, 4]));
        Assert.Throws<InvalidOperationException>(() => new SplicedPromptGenerator(model, new NoStopTok(), backend)
            .Generate(Prompt, ImageId, [features], SamplerChain.FromOptions(SamplingOptions.GreedyPreset), new SplicedPromptOptions(3)));
    }

    private sealed class NoStopTok : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => [];
        public int[] EncodeOrdinary(string text) => [];
        public string Decode(IReadOnlyList<int> ids) => string.Empty;
        public int? SpecialId(string token) => null;
        public int? BosId => 0;
        public int? EosId => null;
        public IReadOnlyList<int> StopIds => [];
        public string? BosToken => null;
        public string? EosToken => null;
    }

    // ---- the decoder through Open: a tiny DeepSeek-V2-shaped checkpoint with a dense first layer and an MoE second one ----

    private const int Experts = 4, ExpertWidth = 8, DenseWidth = 32;

    private static DeepseekOcrConfig TinyMoeConfig() => new()
    {
        ProjectorInputDim = 8,
        Text = new TransformerConfig
        {
            HiddenSize = Hidden, NumLayers = 2, NumHeads = 4, NumKvHeads = 4, HeadDim = 4, IntermediateSize = DenseWidth, VocabSize = Vocab,
            MaxPositionEmbeddings = 256, TieWordEmbeddings = false, Architecture = "deepseek-ocr",
            Moe = new MoeConfig
            {
                NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = ExpertWidth, NormTopKProb = false,
                Scoring = MoeScoring.Softmax, SharedExpertIntermediateSize = ExpertWidth, FirstDenseLayers = 1,
            },
        },
    };

    /// <summary>A checkpoint in the released key spelling (<c>shared_experts</c>), with a vision-tower key that the decoder must skip.</summary>
    private static Dictionary<string, Tensor> TinyMoeCheckpoint(int seed)
    {
        Random rng = new(seed);
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = T(Random(rng, Vocab * Hidden), Vocab, Hidden),
            ["model.norm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden),
            ["lm_head.weight"] = T(Random(rng, Vocab * Hidden), Vocab, Hidden),
            ["model.image_newline"] = T(Random(rng, Hidden), Hidden),
        };
        for (int l = 0; l < 2; l++)
        {
            string p = $"model.layers.{l}";
            w[$"{p}.input_layernorm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden);
            w[$"{p}.post_attention_layernorm.weight"] = T([.. Enumerable.Repeat(1f, Hidden)], Hidden);
            foreach (string name in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
                w[$"{p}.self_attn.{name}.weight"] = T(Random(rng, Hidden * Hidden), Hidden, Hidden);
            void Mlp(string prefix, int width)
            {
                w[$"{prefix}.gate_proj.weight"] = T(Random(rng, width * Hidden), width, Hidden);
                w[$"{prefix}.up_proj.weight"] = T(Random(rng, width * Hidden), width, Hidden);
                w[$"{prefix}.down_proj.weight"] = T(Random(rng, Hidden * width), Hidden, width);
            }
            if (l == 0)
            {
                Mlp($"{p}.mlp", DenseWidth);
                continue;
            }
            w[$"{p}.mlp.gate.weight"] = T(Random(rng, Experts * Hidden), Experts, Hidden);
            for (int e = 0; e < Experts; e++) Mlp($"{p}.mlp.experts.{e}", ExpertWidth);
            Mlp($"{p}.mlp.shared_experts", ExpertWidth);
        }
        return w;
    }

    private static string WriteCheckpoint(Dictionary<string, Tensor> weights)
    {
        string dir = Path.Combine(Path.GetTempPath(), "deepseek-ocr-tiny-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        HartsyInference.ModelAssets.SafeTensors.SafeTensorsWriter.Save(Path.Combine(dir, "model.safetensors"), weights);
        return dir;
    }

    [Fact]
    public void Open_LoadsAMixtureOfExpertsCheckpoint_AndItsCachedDecodeMatchesAFullRecompute()
    {
        string dir = WriteCheckpoint(TinyMoeCheckpoint(21));
        try
        {
            using CpuBackend backend = new();
            using DeepseekOcrDecoder decoder = DeepseekOcrDecoder.Open(dir, TinyMoeConfig(), backend: null);
            using Tensor features = T(Random(new Random(7), 4 * Hidden), 4, Hidden);

            VisionGeneration g = Run(decoder.Model, backend, new Tok(), features, 12);

            Assert.Equal(12, g.Tokens);
            Assert.Equal(Letters(Recompute(decoder.Model, backend, Prompt, features, 12, stop: 99)), g.Text);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Open_NamesTheFirstMissingTensor_AndSkipsTheTowerKeys()
    {
        Dictionary<string, Tensor> weights = TinyMoeCheckpoint(22);
        weights.Remove("model.layers.1.mlp.experts.2.up_proj.weight");
        string dir = WriteCheckpoint(weights);
        try
        {
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => DeepseekOcrDecoder.Open(dir, TinyMoeConfig(), backend: null));
            Assert.Contains("model.layers.1.mlp.experts.2.up_proj.weight", ex.Message);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }

        // Without the removal the same keys load, and the tower key beside them is not read.
        Assert.Null(DeepseekOcrDecoder.FirstMissingKey(TinyMoeCheckpoint(22).ToDictionary(kv => DeepseekOcrDecoder.Rename(kv.Key), kv => kv.Value), TinyMoeConfig().Text));
    }
}
