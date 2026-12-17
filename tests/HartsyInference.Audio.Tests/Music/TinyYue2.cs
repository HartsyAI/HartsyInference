using System.Text;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.LanguageModels.Qwen3;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A YuE2 with random weights and two layers, small enough to run a whole song on a CPU in a second. The vocabulary stays the real
/// 184,704 wide, because the protocol's token ids are fixed.</summary>
internal static class TinyYue2
{
    internal static Qwen3Config Body => new()
    {
        HiddenSize = 16, NumHiddenLayers = 2, NumAttentionHeads = 2, NumKeyValueHeads = 1, HeadDim = 8, IntermediateSize = 32,
    };

    internal static Yue2Config Config => new() { Ar = Body, Nar = Body, MaxLatentFrames = 64, OdeSteps = 2 };

    /// <summary>The language model's weights; a fresh set each call, so two pipelines never share a tensor.</summary>
    internal static Dictionary<string, Tensor> ArWeights(Qwen3Config c)
    {
        Random random = new(11);
        Dictionary<string, Tensor> w = [];
        w["model.embed_tokens.weight"] = Random(random, Yue2Protocol.VocabSize, c.HiddenSize);
        w["lm_head.weight"] = Random(random, Yue2Protocol.VocabSize, c.HiddenSize);
        w["model.norm.weight"] = Ones(c.HiddenSize);
        AddLayers(w, random, c);
        return w;
    }

    /// <summary>The acoustic stack's weights for <paramref name="config"/>.</summary>
    internal static Dictionary<string, Tensor> AcousticWeights(Yue2Config config)
    {
        Random random = new(13);
        Qwen3Config c = config.Nar;
        Dictionary<string, Tensor> w = [];
        w["vae2llm.weight"] = Random(random, c.HiddenSize, config.LatentDim);
        w["vae2llm.bias"] = Random(random, c.HiddenSize);
        w["llm2vae.weight"] = Random(random, config.LatentDim, c.HiddenSize);
        w["llm2vae.bias"] = Random(random, config.LatentDim);
        w["time_embedder.mlp.0.weight"] = Random(random, c.HiddenSize, config.TimestepEmbedWidth);
        w["time_embedder.mlp.0.bias"] = Random(random, c.HiddenSize);
        w["time_embedder.mlp.2.weight"] = Random(random, c.HiddenSize, c.HiddenSize);
        w["time_embedder.mlp.2.bias"] = Random(random, c.HiddenSize);
        w["latent_pos_embed.pe"] = Random(random, config.MaxLatentFrames, c.HiddenSize);
        w["model.norm.weight"] = Ones(c.HiddenSize);
        AddLayers(w, random, c);
        return w;
    }

    /// <summary>A byte-level BPE document with one token per byte and a single merge (the loader refuses a vocabulary with none), so text encodes to its bytes.</summary>
    internal static byte[] TokenizerJson()
    {
        List<int> printable = [.. Enumerable.Range(33, 94), .. Enumerable.Range(161, 12), .. Enumerable.Range(174, 82)];
        StringBuilder vocab = new();
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            // GPT-2's byte-to-unicode table: printable bytes map to themselves, the rest to code points from 256 up.
            int point = printable.Contains(b) ? b : 256 + extra++;
            vocab.Append(vocab.Length == 0 ? "" : ",").Append('"').Append(point == '"' ? "\\\"" : point == '\\' ? "\\\\" : ((char)point).ToString()).Append("\":").Append(b);
        }
        return Encoding.UTF8.GetBytes("{\"model\":{\"type\":\"BPE\",\"vocab\":{" + vocab + ",\"ab\":256},\"merges\":[\"a b\"]}}");
    }

    /// <summary>A whole pipeline over fresh weights; disposing it frees the stacks and the VAE.</summary>
    internal static Yue2Pipeline Pipeline() => Parts().Pipeline;

    /// <summary>A pipeline and the three stages inside it, so a test can name each stage's weights. Disposing the pipeline frees them all.</summary>
    internal sealed record YuePartsOf(Yue2Config Config, Yue2ArLm Ar, Yue2AcousticTransformer Acoustic, OobleckVae Vae, Yue2Pipeline Pipeline,
        IReadOnlyDictionary<string, Tensor> ArCheckpoint, IReadOnlyDictionary<string, Tensor> AcousticCheckpoint) : IDisposable
    {
        public void Dispose() => Pipeline.Dispose();
    }

    /// <summary>A whole pipeline over fresh weights with its stages exposed.</summary>
    /// <param name="mergedDelta">Added to every query projection of both stacks before they load, as a merged LoRA would be; zero leaves the weights alone.</param>
    internal static YuePartsOf Parts(float mergedDelta = 0f, Yue2Config? custom = null, int vaeSeed = 7)
    {
        Yue2Config config = custom ?? Config;
        Yue2ArLm ar = new(config);
        Dictionary<string, Tensor> arWeights = ArWeights(config.Ar);
        Dictionary<string, Tensor> acousticWeights = AcousticWeights(config);
        Merge(arWeights, mergedDelta);
        Merge(acousticWeights, mergedDelta);
        ar.LoadWeights(arWeights);
        Yue2AcousticTransformer acoustic = new(config);
        acoustic.LoadWeights(acousticWeights);
        OobleckVae vae = new(TinyOobleck.ConfigWith(4, config.LatentDim));
        vae.LoadWeights(TinyOobleck.Weights(DType.F32, inputChannels: config.LatentDim, seed: vaeSeed));
        return new YuePartsOf(config, ar, acoustic, vae, new Yue2Pipeline(config, new Yue2Tokenizer(TokenizerJson()), ar, acoustic, vae),
            arWeights, acousticWeights);
    }

    private static void Merge(Dictionary<string, Tensor> weights, float delta)
    {
        if (delta == 0f) return;
        foreach ((string key, Tensor tensor) in weights)
        {
            if (!key.EndsWith(".q_proj.weight", StringComparison.Ordinal)) continue;
            foreach (ref float value in tensor.AsSpan<float>()) value += delta;
        }
    }

    private static void AddLayers(Dictionary<string, Tensor> w, Random random, Qwen3Config c)
    {
        for (int i = 0; i < c.NumHiddenLayers; i++)
        {
            string p = $"model.layers.{i}";
            w[$"{p}.input_layernorm.weight"] = Ones(c.HiddenSize);
            w[$"{p}.post_attention_layernorm.weight"] = Ones(c.HiddenSize);
            w[$"{p}.self_attn.q_proj.weight"] = Random(random, c.QDim, c.HiddenSize);
            w[$"{p}.self_attn.k_proj.weight"] = Random(random, c.KvDim, c.HiddenSize);
            w[$"{p}.self_attn.v_proj.weight"] = Random(random, c.KvDim, c.HiddenSize);
            w[$"{p}.self_attn.o_proj.weight"] = Random(random, c.HiddenSize, c.QDim);
            w[$"{p}.self_attn.q_norm.weight"] = Ones(c.HeadDim);
            w[$"{p}.self_attn.k_norm.weight"] = Ones(c.HeadDim);
            w[$"{p}.mlp.gate_proj.weight"] = Random(random, c.IntermediateSize, c.HiddenSize);
            w[$"{p}.mlp.up_proj.weight"] = Random(random, c.IntermediateSize, c.HiddenSize);
            w[$"{p}.mlp.down_proj.weight"] = Random(random, c.HiddenSize, c.IntermediateSize);
        }
    }

    private static Tensor Random(Random random, params long[] dims)
    {
        Tensor tensor = new(new TensorShape(dims), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = 0.2f * (float)(random.NextDouble() - 0.5);
        return tensor;
    }

    private static Tensor Ones(long size)
    {
        Tensor tensor = new(new TensorShape(size), DType.F32);
        tensor.AsSpan<float>().Fill(1f);
        return tensor;
    }
}
