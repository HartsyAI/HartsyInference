using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

public sealed class GroovaMusicAcousticsTests
{
    [Fact]
    public void EvictIdleVocoderBeforeReleasingOnlyEnoughLanguageWeights()
    {
        using Tensor idle = new(new TensorShape(8), DType.F32);
        using Tensor small = new(new TensorShape(4), DType.F32);
        using Tensor large = new(new TensorShape(32), DType.F16);
        Tensor[] language = [small, large];

        Assert.Equal([idle], GroovaMusicAcoustics.SelectEvictions([idle], language, 32));
        Assert.Equal([idle, large], GroovaMusicAcoustics.SelectEvictions([idle], language, 96));
        Assert.Equal([idle, large, small], GroovaMusicAcoustics.SelectEvictions([idle], language, 97));
        Assert.Empty(GroovaMusicAcoustics.SelectEvictions([], [], 16));
    }

    [Fact]
    public void PatchAndFeedbackMatchIndependentDoublePrecisionCalculation()
    {
        Dictionary<string, Tensor> weights = new();
        using CpuBackend cpu = new();
        try
        {
            AddWeights(weights);
            using GroovaMusicAcoustics model = new(cpu, weights, new float[64], Enumerable.Repeat(1f, 64).ToArray());
            using Tensor hidden = Values("main", new TensorShape(1, 32));
            using Tensor residual = Values("residual", hidden.Shape);
            using Tensor history = Values("history", new TensorShape(16, 64));
            using Tensor patch = model.GeneratePatch(hidden, residual, history, 2, 4, 1.5f, new FixedSeed(), default);
            // NumPy float64, 16 two-dimensional heads, RandomState(42), four Euler intervals and two valid history patches.
            ReadOnlySpan<float> samples = patch.AsReadOnlySpan<float>();
            Close([-0.58836432f, -2.30592212f, 0.82915496f, -0.84572854f, -1.14156818f],
                [samples[0], samples[35], samples[128], samples[224], samples[255]]);
            using Tensor encoded = model.Encode(patch);
            Close([0.36203936f, 0.21726409f, -1.42119042f, 0.02337461f, 0.6489021f, 0.1449866f], encoded.AsReadOnlySpan<float>());
            using Tensor quantized = model.Quantize(encoded);
            Close([0.02430556f, 0.18402778f, -0.27864583f, 0.04340278f, 0.22743056f, 0.15104167f], quantized.AsReadOnlySpan<float>());
            Assert.True(model.ShouldStop(encoded));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void ReusedFlowBuffersMatchFreshModelAfterConditioningChanges()
    {
        Dictionary<string, Tensor> weights = [];
        using CpuBackend cpu = new();
        try
        {
            AddWeights(weights);
            float[] mean = new float[64], std = Enumerable.Repeat(1f, 64).ToArray();
            using GroovaMusicAcoustics reused = new(cpu, weights, mean, std);
            using GroovaMusicAcoustics fresh = new(cpu, weights, mean, std);
            using Tensor main = Values("main", new TensorShape(1, 32));
            using Tensor residual = Values("residual", main.Shape);
            using Tensor history = Values("history", new TensorShape(16, 64));
            using Tensor first = reused.GeneratePatch(main, residual, history, 0, 4, 1.5f, new FixedSeed(), default);
            using Tensor next = reused.GeneratePatch(residual, main, history, 4, 6, 1.5f, new FixedSeed(), default);
            using Tensor expected = fresh.GeneratePatch(residual, main, history, 4, 6, 1.5f, new FixedSeed(), default);
            Assert.False(first.AsReadOnlySpan<float>().SequenceEqual(next.AsReadOnlySpan<float>()));
            Assert.True(expected.AsReadOnlySpan<float>().SequenceEqual(next.AsReadOnlySpan<float>()));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void EarlyLayersIsolateOnlyHistoryKeysFromNonHistoryQueries()
    {
        float[] mask = new float[23 * 23];
        GroovaMusicAcoustics.WriteMask(mask);
        for (int q = 0; q < 23; q++)
        {
            for (int k = 0; k < 23; k++)
            {
                bool blocked = (q < 3 || q >= 19) && k is >= 3 and < 19;
                Assert.Equal(blocked ? float.NegativeInfinity : 0, mask[q * 23 + k]);
            }
        }
    }

    internal static void AddWeights(Dictionary<string, Tensor> weights, int lmWidth = 32)
    {
        const string dit = "feat_decoder.estimator.";
        Linear("lm_to_dit_proj", 32, lmWidth);
        Linear("res_to_dit_proj", 32, lmWidth);
        Linear("fsq_layer.in_proj", 32, lmWidth);
        Linear("fsq_layer.out_proj", lmWidth, 32);
        Linear("stop_proj", lmWidth, lmWidth);
        Linear("stop_head", 2, lmWidth, false);
        Linear("feat_encoder.in_proj", 32, 64);
        Linear("enc_to_lm_proj", lmWidth, 32);
        Add("feat_encoder.special_token", new TensorShape(1, 1, 1, 32));
        Linear(dit + "in_proj", 32, 64);
        Linear(dit + "cond_proj", 32, 64);
        Linear(dit + "out_proj", 64, 32);
        Linear(dit + "time_mlp.linear_1", 32, 32);
        Linear(dit + "time_mlp.linear_2", 32, 32);
        Linear(dit + "delta_time_mlp.linear_1", 32, 32);
        Linear(dit + "delta_time_mlp.linear_2", 32, 32);
        Stack("feat_encoder.encoder", 12, true);
        Stack(dit + "decoder", 16, false);

        void Add(string name, TensorShape shape) => weights.Add(name, Values(name, shape));

        void Linear(string name, int output, int input, bool bias = true)
        {
            Add(name + ".weight", new TensorShape(output, input));
            if (bias) Add(name + ".bias", new TensorShape(output));
        }

        void Norm(string name)
        {
            Add(name, new TensorShape(32));
            weights[name].AsSpan<float>().Fill(1);
        }

        void Stack(string name, int layers, bool bias)
        {
            Norm(name + ".norm.weight");
            for (int i = 0; i < layers; i++)
            {
                string prefix = $"{name}.layers.{i}.";
                Norm(prefix + "input_layernorm.weight");
                Norm(prefix + "post_attention_layernorm.weight");
                Linear(prefix + "self_attn.q_proj", 32, 32, bias);
                Linear(prefix + "self_attn.k_proj", 32, 32, bias);
                Linear(prefix + "self_attn.v_proj", 32, 32, bias);
                Linear(prefix + "self_attn.o_proj", 32, 32, false);
                Linear(prefix + "mlp.gate_proj", 48, 32, false);
                Linear(prefix + "mlp.up_proj", 48, 32, false);
                Linear(prefix + "mlp.down_proj", 32, 48, false);
            }
        }
    }

    private static Tensor Values(string name, TensorShape shape)
    {
        Tensor tensor = new(shape, DType.F32);
        int salt = name.Sum(c => (int)c);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = ((i * 13 + i / 7 + salt) % 23 - 11) / 128f;
        return tensor;
    }

    private static void Close(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        for (int i = 0; i < expected.Length; i++) Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0, 1e-4f);
    }

    private sealed class FixedSeed : Random
    {
        public override int Next() => 42;
    }
}
