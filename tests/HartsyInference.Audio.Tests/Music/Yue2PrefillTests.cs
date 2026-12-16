using HartsyInference.Audio.Models.LanguageModels.Qwen3;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>The YuE2 language model's prefill honours a cancel token between layers, and the logit window each phase reads.</summary>
public sealed class Yue2PrefillTests
{
    private static Dictionary<string, Tensor> TinyWeights(Qwen3Config c)
    {
        Random random = new(11);
        Dictionary<string, Tensor> w = [];
        void Add(string key, params long[] dims)
        {
            Tensor t = new(new TensorShape(dims), DType.F32);
            Span<float> values = t.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = 0.2f * (float)(random.NextDouble() - 0.5);
            w[key] = t;
        }
        void Norm(string key, long size)
        {
            Add(key, size);
            Span<float> values = w[key].AsSpan<float>();
            values.Fill(1f);
        }
        Add("model.embed_tokens.weight", Yue2Protocol.VocabSize, c.HiddenSize);
        Add("lm_head.weight", Yue2Protocol.VocabSize, c.HiddenSize);
        Norm("model.norm.weight", c.HiddenSize);
        for (int i = 0; i < c.NumHiddenLayers; i++)
        {
            string p = $"model.layers.{i}";
            Norm($"{p}.input_layernorm.weight", c.HiddenSize);
            Norm($"{p}.post_attention_layernorm.weight", c.HiddenSize);
            Add($"{p}.self_attn.q_proj.weight", c.QDim, c.HiddenSize);
            Add($"{p}.self_attn.k_proj.weight", c.KvDim, c.HiddenSize);
            Add($"{p}.self_attn.v_proj.weight", c.KvDim, c.HiddenSize);
            Add($"{p}.self_attn.o_proj.weight", c.HiddenSize, c.QDim);
            Norm($"{p}.self_attn.q_norm.weight", c.HeadDim);
            Norm($"{p}.self_attn.k_norm.weight", c.HeadDim);
            Add($"{p}.mlp.gate_proj.weight", c.IntermediateSize, c.HiddenSize);
            Add($"{p}.mlp.up_proj.weight", c.IntermediateSize, c.HiddenSize);
            Add($"{p}.mlp.down_proj.weight", c.HiddenSize, c.IntermediateSize);
        }
        return w;
    }

    [Fact]
    public void ACancelledTokenStopsAPrefillWithoutCommittingItToTheCache()
    {
        Qwen3Config body = new()
        {
            HiddenSize = 16, NumHiddenLayers = 2, NumAttentionHeads = 2, NumKeyValueHeads = 1, HeadDim = 8, IntermediateSize = 32,
        };
        Dictionary<string, Tensor> weights = TinyWeights(body);
        using Yue2ArLm lm = new(new Yue2Config { Ar = body, Nar = body });
        lm.LoadWeights(weights);
        using CpuBackend cpu = new();
        float[] logits = Yue2ArLm.AllocateLogits(Yue2Phase.Semantic);

        using IKvCache stopped = lm.CreateCache(8);
        using CancellationTokenSource cancel = new();
        cancel.Cancel();
        Assert.Throws<OperationCanceledException>(
            () => lm.Forward(cpu, [1, 2, 3], posStart: 0, stopped, logits, Yue2Phase.Semantic, cancel.Token));
        Assert.Equal(0, stopped.CurrentLength);

        using IKvCache whole = lm.CreateCache(8);
        lm.Forward(cpu, [1, 2, 3], posStart: 0, whole, logits, Yue2Phase.Semantic, CancellationToken.None);
        Assert.Equal(3, whole.CurrentLength);
        Assert.Contains(logits, v => v != 0f);
        foreach (Tensor tensor in weights.Values) tensor.Dispose();
    }

    [Theory]
    [InlineData(Yue2Phase.Abc)]
    [InlineData(Yue2Phase.Semantic)]
    public void TheWindowHelperCopiesTheRowsThePhaseSamplesFrom(Yue2Phase phase)
    {
        float[] head = new float[Yue2Protocol.VocabSize];
        for (int i = 0; i < head.Length; i++) head[i] = i;
        (int start, int count) = Yue2Protocol.Window(phase);
        float[] window = Yue2ArLm.AllocateLogits(phase);

        Yue2HeadWindow.Copy(head, phase, window);

        Assert.Equal(start, (int)window[0]);
        Assert.Equal(start + count - 1, (int)window[^1]);
    }

    [Theory]
    [InlineData(Yue2Phase.Abc)]
    [InlineData(Yue2Phase.Semantic)]
    public void AHeadTooShortForTheWindowIsRefused(Yue2Phase phase)
    {
        (int start, int count) = Yue2Protocol.Window(phase);

        Assert.Throws<InvalidOperationException>(
            () => Yue2HeadWindow.Copy(new float[start + count - 1], phase, new float[count]));
    }
}
