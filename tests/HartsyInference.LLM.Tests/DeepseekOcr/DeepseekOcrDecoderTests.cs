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

    private sealed class Tok : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => [.. text.Select(c => 100 + c)];
        public int[] EncodeOrdinary(string text) => Encode(text, false);
        public string Decode(IReadOnlyList<int> ids) => string.Join(",", ids);
        public int? SpecialId(string token) => token == DeepseekOcrPrompt.BosLiteral ? 0 : null;
        public int? BosId => 0;
        public int? EosId => 1;
        public IReadOnlyList<int> StopIds => [99];
        public string? BosToken => DeepseekOcrPrompt.BosLiteral;
        public string? EosToken => DeepseekOcrPrompt.EosLiteral;
    }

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

    [Fact]
    public void SplicedPrompt_GrowsItsCacheWithoutChangingTheReply_AndMatchesAFullRecompute()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(11);
        Random rng = new(5);
        using Tensor features = T(Random(rng, 4 * Hidden), 4, Hidden);
        int[] prompt = [0, 3, ImageId, ImageId, ImageId, ImageId, 5, 9];
        Tok tok = new();

        string Run(int initialCache, int maxNew, out int tokens)
        {
            SplicedPromptGenerator generator = new(model, tok, backend);
            VisionGeneration g = generator.Generate(prompt, ImageId, [features], SamplerChain.FromOptions(SamplingOptions.GreedyPreset),
                new SplicedPromptOptions(maxNew, initialCache));
            tokens = g.Tokens;
            return g.Text;
        }

        // A cache of one extra position grows on almost every step; the reply must not depend on it.
        string small = Run(1, 40, out int smallTokens);
        string large = Run(1000, 40, out int largeTokens);
        Assert.Equal(large, small);
        Assert.Equal(largeTokens, smallTokens);
        Assert.True(largeTokens == 40, $"the test needs a reply long enough to cross several cache growths, got {largeTokens}");

        int[] expected = Recompute(model, backend, prompt, features, 40, stop: 99);
        Assert.Equal(string.Join(",", expected), large);
    }

    [Fact]
    public void SplicedPrompt_StopsAtTheLimitAndReportsIt_AndRefusesMismatchedPlaceholders()
    {
        using CpuBackend backend = new();
        GenericTransformer model = Tiny(12);
        using Tensor features = T(Random(new Random(6), 4 * Hidden), 4, Hidden);
        SplicedPromptGenerator generator = new(model, new Tok(), backend);
        int[] prompt = [0, ImageId, ImageId, ImageId, ImageId, 4];
        SamplerChain greedy = SamplerChain.FromOptions(SamplingOptions.GreedyPreset);

        VisionGeneration capped = generator.Generate(prompt, ImageId, [features], greedy, new SplicedPromptOptions(3));
        Assert.True(capped.Tokens <= 3);
        Assert.Equal(prompt.Length, capped.PromptTokens);
        Assert.Throws<ArgumentException>(() => generator.Generate([0, ImageId, 4], ImageId, [features], greedy, new SplicedPromptOptions(3)));
    }
}
