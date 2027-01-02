using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Inkling2;

/// <summary>Equivalent tiny sidecars with one sliding and one global draft stage, GQA and a rank-three recurrent head.</summary>
public sealed class Inkling2DsparkTests : IDisposable
{
    private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory("inkling-draft-");
    private readonly CpuBackend _backend = new();
    private readonly List<Tensor> _owned = [];
    private readonly Inkling2Config _target = new()
    {
        Sliding = new bool[4], CoreStart = 1, CoreEnd = 3, Passes = 2, MaxContext = 16, ConvSize = 3,
        HiddenSize = 8, VocabSize = 13, PaddedVocabSize = 16, LogitCap = 30,
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ProposalMatchesReferenceAfterInjectionRollbackAndReplay(bool gguf)
    {
        Tensor embedding = Make(1, new(16, 8)), norm = Make(2, new(8), true), head = Make(3, new(16, 8));
        string path = WriteDraft(gguf, norm, head);
        Assert.True(Inkling2Dspark.Supports(path));
        using Inkling2Dspark draft = new(path, _target, _backend, embedding, norm, head);
        Assert.Equal(new[] { 1, 3, 6 }, draft.TargetLayers);
        Assert.Equal(4, draft.BlockSize);
        Assert.Empty(draft.Propose(3, 3));
        Tensor[] taps = [Make(100, new(16, 8)), Make(101, new(16, 8)), Make(102, new(16, 8))];
        void Inject(int start, int count)
        {
            using Tensor a = taps[0].SliceRows(start, count);
            using Tensor b = taps[1].SliceRows(start, count);
            using Tensor c = taps[2].SliceRows(start, count);
            draft.Append([a, b, c], start);
        }

        // Greedy ids from a separate float64 NumPy evaluation of the release's two-track attention and recurrent equations.
        Inject(0, 2);
        Assert.Equal(new[] { 1, 3, 3 }, draft.Propose(3, 3));
        Inject(2, 3);
        Assert.Equal(new[] { 11, 7 }, draft.Propose(3, 2));
        Inject(5, 4);
        Assert.Equal(new[] { 5, 10, 7 }, draft.Propose(3, 3));
        Assert.Equal(new[] { 3, 7 }, draft.Propose(3, 2));
        draft.Truncate(2);
        Assert.Equal(new[] { 1, 3, 3 }, draft.Propose(3, 3));
        draft.Truncate(0);
        Inject(0, 9);
        Assert.Equal(new[] { 5, 10, 7 }, draft.Propose(3, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => draft.Truncate(10));
        Assert.Throws<ArgumentException>(() => Inject(10, 1));
        Assert.Throws<InvalidDataException>(() => new Inkling2Dspark(path, _target with { Passes = 1 }, _backend, embedding, norm, head));
    }

    private string WriteDraft(bool gguf, Tensor embedNorm, Tensor head)
    {
        Dictionary<string, Tensor> tensors = [];
        Tensor mask = Make(4, new(8)), fuse = Make(5, new(3, 3));
        tensors[gguf ? "output_norm.weight" : "norm.weight"] = Make(6, new(8), true);
        tensors[gguf ? "markov_ctx_norm.weight" : "markov_head.dflare_norm.weight"] = Make(7, new(8), true);
        tensors[gguf ? "markov_w1.weight" : "markov_head.markov_w1.weight"] = Make(8, new(16, 3));
        tensors[gguf ? "joint_proj.weight" : "markov_head.rnn_proj.weight"] = Make(9, new(9, 22));
        tensors[gguf ? "joint_proj.bias" : "markov_head.rnn_proj.bias"] = Make(10, new(9));
        Tensor correction = Make(11, new(8, 3)), bias = Make(12, new(8));
        for (int layer = 0; layer < 2; layer++)
        {
            int seed = 20 + 20 * layer;
            void Add(string hf, string name, TensorShape shape) =>
                tensors[gguf ? $"blk.{layer}.{name}.weight" : $"layers.{layer}.{hf}.weight"] = Make(seed++, shape, shape.Rank == 1);
            Add("dflare_norm", "ctx_norm", new(8));
            Add("input_layernorm", "attn_norm", new(8));
            Add("self_attn.q_proj", "attn_q", new(8, 8));
            Add("self_attn.q_norm", "attn_q_norm", new(4));
            Add("self_attn.k_proj", "attn_k", new(4, 8));
            Add("self_attn.k_norm", "attn_k_norm", new(4));
            Add("self_attn.v_proj", "attn_v", new(4, 8));
            Add("self_attn.k_proj_ctx", "attn_k_ctx", new(4, 8));
            Add("self_attn.k_norm_ctx", "attn_k_ctx_norm", new(4));
            Add("self_attn.v_proj_ctx", "attn_v_ctx", new(4, 8));
            Add("self_attn.o_proj", "attn_output", new(8, 8));
            Add("post_attention_layernorm", "ffn_norm", new(8));
            Add("mlp.gate_proj", "ffn_gate", new(12, 8));
            Add("mlp.up_proj", "ffn_up", new(12, 8));
            Add("mlp.down_proj", "ffn_down", new(8, 12));
        }
        if (!gguf)
        {
            string path = Path.Combine(_dir.FullName, "mtp.safetensors");
            tensors["markov_head.hidden_out.weight"] = correction;
            tensors["markov_head.hidden_out.bias"] = bias;
            tensors["mask_embed"] = mask;
            tensors["fuse_weight"] = fuse;
            SafeTensorsWriter.Save(path, tensors);
            File.WriteAllText(Path.Combine(_dir.FullName, "config.json"), """
                {"mtp_config":{"markov_head_type":"rnn_hidden","num_hidden_layers":2,"local_layer_ids":[0],
                "hidden_size":8,"intermediate_size":12,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
                "block_size":4,"sliding_window_size":2,"rms_norm_eps":1e-6,"rope_theta":10000,"target_layer_ids":[1,3,6]}}
                """);
            return path;
        }
        Tensor masks = Make(0, new(3, 8));
        for (int i = 0; i < 3; i++)
        {
            mask.AsReadOnlySpan<float>().CopyTo(masks.AsSpan<float>()[(8 * i)..]);
            Tensor mix = Make(0, new(3));
            SamplerMath.Softmax(fuse.AsReadOnlySpan<float>().Slice(i * 3, 3), mix.AsSpan<float>());
            tensors[i == 2 ? "markov_ctx_mix.weight" : $"blk.{i}.ctx_mix.weight"] = mix;
        }
        tensors["mask_embd.weight"] = masks;
        tensors["token_embd_norm.weight"] = embedNorm;
        tensors["markov_w2.weight"] = Fold(head, correction, 3);
        tensors["markov_w2.bias"] = Fold(head, bias, 1);
        return WriteGguf(tensors);
    }

    private string WriteGguf(Dictionary<string, Tensor> tensors)
    {
        string path = Path.Combine(_dir.FullName, "dspark.gguf");
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", "dflash");
        void Set(string key, object value) => writer.SetMetadata("dflash." + key, value);
        Set("has_markov_context", true);
        Set("sample_from_anchor", false);
        Set("has_confidence_head", false);
        Set("target_layers", new[] { 1, 3, 6 });
        Set("block_count", 2);
        Set("block_size", 4);
        Set("embedding_length", 8);
        Set("feed_forward_length", 12);
        Set("attention.head_count", 2);
        Set("attention.head_count_kv", 1);
        Set("attention.key_length", 4);
        Set("attention.value_length", 4);
        Set("attention.sliding_window_pattern", new[] { true, false });
        Set("attention.sliding_window", 3);
        Set("attention.layer_norm_rms_epsilon", 1e-6f);
        Set("rope.dimension_count", 4);
        Set("rope.freq_base", 10000f);
        foreach ((string key, Tensor value) in tensors) writer.AddTensor(key, value);
        writer.Flush();
        return path;
    }

    private Tensor Fold(Tensor head, Tensor correction, int width)
    {
        Tensor folded = Make(0, width == 1 ? new(13) : new(13, width));
        Span<float> values = folded.AsSpan<float>();
        values.Clear();
        for (int i = 0; i < 13; i++)
            for (int j = 0; j < width; j++)
                for (int k = 0; k < 8; k++)
                    values[i * width + j] += head.AsReadOnlySpan<float>()[i * 8 + k] * correction.AsReadOnlySpan<float>()[k * width + j];
        return folded;
    }

    private Tensor Make(int seed, TensorShape shape, bool norm = false)
    {
        Tensor tensor = new(shape, DType.F32);
        _owned.Add(tensor);
        Span<float> x = tensor.AsSpan<float>();
        uint state = (uint)seed;
        for (int i = 0; i < x.Length; i++)
        {
            state = unchecked(1664525u * state + 1013904223u);
            x[i] = ((state >> 24) - 128f) / 256f + (norm ? 1f : 0f);
        }
        return tensor;
    }

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _backend.Dispose();
        _dir.Delete(recursive: true);
    }
}
