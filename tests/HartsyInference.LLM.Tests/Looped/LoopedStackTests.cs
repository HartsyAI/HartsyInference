using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Looped;

/// <summary>A layer stack that runs more than once per token (Nanbeige4.3-3B): the looped forward equals the same layers written out end to end, a cached decode equals a full recompute, and every entry point
/// that would run the stack once refuses it.</summary>
public sealed unsafe class LoopedStackTests
{
    private const float Tolerance = 1e-4f;
    private const int Layers = 2;
    private const int Vocab = 24;

    private static TransformerConfig Cfg(int layers, int loops, bool skipLoopNorm) => new()
    {
        HiddenSize = 16, NumLayers = layers, NumHeads = 4, NumKvHeads = 2, HeadDim = 4, IntermediateSize = 32, VocabSize = Vocab,
        MaxPositionEmbeddings = 256, QkNorm = false, TieWordEmbeddings = false, LoopCount = loops, SkipLoopFinalNorm = skipLoopNorm,
    };

    private static Tensor Random2(Random rng, int a, int b) => Random1(rng, new TensorShape(a, b));

    private static Tensor Random1(Random rng, TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        float* p = (float*)t.DataPointer;
        for (long i = 0; i < t.ElementCount; i++) p[i] = (float)(rng.NextDouble() - 0.5) * 0.4f;
        return t;
    }

    private static Tensor Norm(Random rng, int n)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        float* p = (float*)t.DataPointer;
        for (int i = 0; i < n; i++) p[i] = 1f + (float)(rng.NextDouble() - 0.5) * 0.2f;
        return t;
    }

    /// <summary>The weights of physical layer <paramref name="source"/> stored under layer index <paramref name="target"/>; one seed per source layer, so a stack that repeats a layer repeats its numbers.</summary>
    private static void AddLayer(Dictionary<string, Tensor> w, TransformerConfig c, int source, int target)
    {
        Random rng = new(1000 + source);
        string p = $"model.layers.{target}";
        w[$"{p}.input_layernorm.weight"] = Norm(rng, c.HiddenSize);
        w[$"{p}.post_attention_layernorm.weight"] = Norm(rng, c.HiddenSize);
        w[$"{p}.self_attn.q_proj.weight"] = Random2(rng, c.QDim, c.HiddenSize);
        w[$"{p}.self_attn.k_proj.weight"] = Random2(rng, c.KvDim, c.HiddenSize);
        w[$"{p}.self_attn.v_proj.weight"] = Random2(rng, c.KvDim, c.HiddenSize);
        w[$"{p}.self_attn.o_proj.weight"] = Random2(rng, c.HiddenSize, c.QDim);
        w[$"{p}.mlp.gate_proj.weight"] = Random2(rng, c.IntermediateSize, c.HiddenSize);
        w[$"{p}.mlp.up_proj.weight"] = Random2(rng, c.IntermediateSize, c.HiddenSize);
        w[$"{p}.mlp.down_proj.weight"] = Random2(rng, c.HiddenSize, c.IntermediateSize);
    }

    /// <summary>Embedding, head and final norm are shared by every stack here; layer i of the result holds physical layer <c>i % physicalLayers</c>.</summary>
    private static Dictionary<string, Tensor> Weights(TransformerConfig c, int physicalLayers)
    {
        Random rng = new(7);
        Dictionary<string, Tensor> w = new()
        {
            ["model.embed_tokens.weight"] = Random2(rng, c.VocabSize, c.HiddenSize),
            ["lm_head.weight"] = Random2(rng, c.VocabSize, c.HiddenSize),
            ["model.norm.weight"] = Norm(rng, c.HiddenSize),
        };
        for (int i = 0; i < c.NumLayers; i++) AddLayer(w, c, i % physicalLayers, i);
        return w;
    }

    private sealed class Rig : IDisposable
    {
        private readonly Dictionary<string, Tensor> _weights;
        public readonly CpuBackend Backend = new();
        public readonly GenericTransformer Transformer;
        public readonly TransformerConfig Config;

        public Rig(TransformerConfig config, int physicalLayers)
        {
            Config = config;
            _weights = Weights(config, physicalLayers);
            Transformer = new GenericTransformer(config);
            Transformer.LoadWeights(_weights, "model");
        }

        public Tensor Embeds(int[] ids)
        {
            Tensor e = new(new TensorShape(1, ids.Length, Config.HiddenSize), DType.F32);
            Transformer.EmbedLookup(e, ids);
            return e;
        }

        public void Dispose()
        {
            Transformer.Dispose();
            Backend.Dispose();
            foreach (Tensor t in _weights.Values) t.Dispose();
        }
    }

    private static int[] Prompt(int length)
    {
        Random rng = new(99);
        int[] ids = new int[length];
        for (int i = 0; i < length; i++) ids[i] = rng.Next(0, Vocab - 1);
        return ids;
    }

    private static float[] Values(Tensor t)
    {
        float[] values = new float[t.ElementCount];
        new ReadOnlySpan<float>((float*)t.DataPointer, values.Length).CopyTo(values);
        return values;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float worst = 0f;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        return worst;
    }

    [Fact]
    public void SkippedLoopNorm_EqualsThePlainStackOfTheSameLayersTwice()
    {
        using Rig looped = new(Cfg(Layers, 2, skipLoopNorm: true), Layers);
        using Rig plain = new(Cfg(Layers * 2, 1, skipLoopNorm: false), Layers);
        int[] prompt = Prompt(7);

        using Tensor embeds = looped.Embeds(prompt);
        using FixedKvCache loopedCache = new(Layers * 2, 1, 2, 4, 32);
        using Tensor actual = looped.Transformer.ForwardLooped(looped.Backend, embeds, prompt.Length, 0, loopedCache);
        using FixedKvCache plainCache = new(Layers * 2, 1, 2, 4, 32);
        using Tensor expected = plain.Transformer.Forward(plain.Backend, prompt, 0, plainCache);

        Assert.True(MaxDiff(Values(expected), Values(actual)) < Tolerance);
        Assert.Equal(prompt.Length, loopedCache.CurrentLength);
    }

    [Fact]
    public void NormAfterEveryLoop_EqualsTwoPassesThroughOneStack()
    {
        using Rig looped = new(Cfg(Layers, 2, skipLoopNorm: false), Layers);
        using Rig single = new(Cfg(Layers, 1, skipLoopNorm: false), Layers);
        int[] prompt = Prompt(6);

        using Tensor embeds = looped.Embeds(prompt);
        using FixedKvCache loopedCache = new(Layers * 2, 1, 2, 4, 32);
        using Tensor actual = looped.Transformer.ForwardLooped(looped.Backend, embeds, prompt.Length, 0, loopedCache);

        using Tensor first = single.Embeds(prompt);
        using FixedKvCache cacheOne = new(Layers, 1, 2, 4, 32);
        using Tensor afterFirst = single.Transformer.ForwardEmbeds(single.Backend, first, prompt.Length, 0, cacheOne);
        using FixedKvCache cacheTwo = new(Layers, 1, 2, 4, 32);
        using Tensor expected = single.Transformer.ForwardEmbeds(single.Backend, afterFirst, prompt.Length, 0, cacheTwo);

        Assert.True(MaxDiff(Values(expected), Values(actual)) < Tolerance);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CachedDecode_EqualsFullRecompute(bool skipLoopNorm)
    {
        using Rig rig = new(Cfg(Layers, 2, skipLoopNorm), Layers);
        int[] ids = Prompt(9);
        int hidden = rig.Config.HiddenSize;

        using Tensor all = rig.Embeds(ids);
        using FixedKvCache full = new(Layers * 2, 1, 2, 4, 32);
        using Tensor fullHidden = rig.Transformer.ForwardLooped(rig.Backend, all, ids.Length, 0, full);
        float[] expected = Values(fullHidden)[((ids.Length - 1) * hidden)..];

        using FixedKvCache cache = new(Layers * 2, 1, 2, 4, 32);
        using (Tensor head = rig.Embeds(ids[..6]))
        using (Tensor ignored = rig.Transformer.ForwardLooped(rig.Backend, head, 6, 0, cache)) { }
        float[] last = [];
        for (int i = 6; i < ids.Length; i++)
        {
            using Tensor one = rig.Embeds([ids[i]]);
            using Tensor h = rig.Transformer.ForwardLooped(rig.Backend, one, 1, cache.CurrentLength, cache);
            last = Values(h);
        }

        Assert.Equal(ids.Length, cache.CurrentLength);
        Assert.True(MaxDiff(expected, last) < Tolerance);
    }

    [Fact]
    public void ALoopedStack_IsNotTheSameAsRunningItOnce()
    {
        using Rig looped = new(Cfg(Layers, 2, skipLoopNorm: false), Layers);
        using Rig once = new(Cfg(Layers, 1, skipLoopNorm: false), Layers);
        int[] prompt = Prompt(5);

        using Tensor embeds = looped.Embeds(prompt);
        using FixedKvCache loopedCache = new(Layers * 2, 1, 2, 4, 32);
        using Tensor twice = looped.Transformer.ForwardLooped(looped.Backend, embeds, prompt.Length, 0, loopedCache);
        using FixedKvCache onceCache = new(Layers, 1, 2, 4, 32);
        using Tensor single = once.Transformer.Forward(once.Backend, prompt, 0, onceCache);

        Assert.True(MaxDiff(Values(single), Values(twice)) > 1e-2f);
    }

    [Fact]
    public void EveryEntryPointThatWouldRunTheStackOnce_RefusesIt()
    {
        using Rig looped = new(Cfg(Layers, 2, skipLoopNorm: false), Layers);
        using FixedKvCache cache = new(Layers * 2, 1, 2, 4, 32);

        NotSupportedException forward = Assert.Throws<NotSupportedException>(() => looped.Transformer.Forward(looped.Backend, [1, 2, 3], 0, cache));
        Assert.Contains("loop", forward.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Throws<NotSupportedException>(() => new GenericTransformerModel(looped.Transformer, looped.Backend));
    }

    [Fact]
    public void GenerationModels_PicksTheAdapterThatMatchesTheStack()
    {
        using Rig looped = new(Cfg(Layers, 2, skipLoopNorm: false), Layers);
        using Rig plain = new(Cfg(Layers, 1, skipLoopNorm: false), Layers);

        using IGenerationModel loopedModel = GenerationModels.For(looped.Transformer, looped.Backend);
        using IGenerationModel plainModel = GenerationModels.For(plain.Transformer, plain.Backend);

        Assert.IsType<LoopedStackModel>(loopedModel);
        Assert.IsType<GenericTransformerModel>(plainModel);
        Assert.Equal(Layers * 2, loopedModel.Info.NumLayers);
        Assert.False(loopedModel.Capabilities.SupportsBatchDecode);
    }

    private sealed class StubTokenizer : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => throw new NotSupportedException();
        public int[] EncodeOrdinary(string text) => throw new NotSupportedException();
        public string Decode(IReadOnlyList<int> ids) => string.Join(",", ids);
        public int? SpecialId(string token) => null;
        public int? BosId => null;
        public int? EosId => Vocab - 1;
        public IReadOnlyList<int> StopIds => [Vocab - 1];
        public string? BosToken => null;
        public string? EosToken => null;
    }

    /// <summary>The pipeline over <see cref="LoopedStackModel"/> picks the same tokens as a loop that recomputes the whole sequence from an empty cache at every step.</summary>
    [Fact]
    public void Pipeline_GreedyTokensEqualFullRecomputeAtEveryStep()
    {
        using Rig rig = new(Cfg(Layers, 2, skipLoopNorm: false), Layers);
        int[] prompt = Prompt(5);
        const int steps = 6;

        List<int> expected = [];
        List<int> sequence = [.. prompt];
        for (int step = 0; step < steps; step++)
        {
            using Tensor embeds = rig.Embeds([.. sequence]);
            using FixedKvCache cache = new(Layers * 2, 1, 2, 4, 64);
            using Tensor hidden = rig.Transformer.ForwardLooped(rig.Backend, embeds, sequence.Count, 0, cache);
            using Tensor logits = rig.Transformer.ProjectLogits(rig.Backend, hidden, sequence.Count);
            float[] row = Values(logits)[((sequence.Count - 1) * Vocab)..];
            int next = 0;
            for (int i = 1; i < row.Length; i++) if (row[i] > row[next]) next = i;
            if (next == Vocab - 1) break;
            expected.Add(next);
            sequence.Add(next);
        }

        TextGenerationPipeline pipeline = new(rig.Transformer, new StubTokenizer(), rig.Backend, new RawCompletionTemplate());
        GenerationResult result = pipeline.Generate(new GenerationRequest
        {
            RawTokenIds = prompt, MaxTokens = steps, Sampling = SamplingOptions.Default with { Greedy = true }, SpeculativeDecode = false,
        });

        Assert.Equal(expected, result.TokenIds.ToList());
        Assert.NotEmpty(expected);
    }
}
