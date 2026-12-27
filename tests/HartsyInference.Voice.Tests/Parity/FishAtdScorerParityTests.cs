using HartsyInference.Audio.Models.FishAtd;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.Voice.Turns.Fish;
using Xunit;

namespace HartsyInference.Voice.Tests.Parity;

public sealed class FishAtdScorerParityTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    [Trait("Category", "SyntheticSmoke")]
    public void StreamAndRolloverMatchTheFullSequenceReference(bool warmUp)
    {
        // NumPy F64, one continuous STFT including the initial 1.28 s silence. Run the entire
        // causal text sequence from scratch at every step, clearing it before the third window.
        float[][] expected =
        [
            [-0.291376169f, 0.621689991f, -0.328611422f, 0.307217661f, -0.334518472f, -0.254230786f, 0.381598297f, -0.306683693f],
            [-0.293268478f, 0.639240643f, -0.315652001f, 0.318520516f, -0.325818728f, -0.250328155f, 0.383844362f, -0.303202586f],
            [-0.309023569f, 0.462837016f, -0.394906018f, 0.317065403f, -0.359982455f, -0.433147081f, 0.278824340f, -0.309905563f]
        ];
        using CpuBackend cpu = new();
        Dictionary<string, Tensor> weights = [];
        try
        {
            using FishAtdScorer scorer = Build(cpu, weights);
            if (warmUp)
            {
                Assert.Throws<OperationCanceledException>(() => scorer.WarmUp(new CancellationToken(true)));
                scorer.WarmUp();
            }
            float[] samples = Signal();
            float[] output = new float[8];
            for (int step = 0; step <= 3; step++)
            {
                int index = step % 3;
                int offset = index * 5120;
                VoiceInterruptionWindow window = new(Guid.Empty, offset, 1, index == 0 && (step != 0 || !warmUp), samples.AsMemory(offset, 5120))
                {
                    Lookahead = samples.AsMemory(offset + 5120, 240)
                };
                scorer.Score(window, index == 2 ? FishTurnToken.ThirdParty : null, output, default);
                if (step == 0) Assert.Throws<InvalidOperationException>(() => scorer.WarmUp());
                for (int k = 0; k < output.Length; k++)
                {
                    Assert.InRange(MathF.Abs(expected[index][k] - output[k]), 0f, 1e-5f);
                }
            }
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    private static float[] Signal()
    {
        float[] samples = new float[3 * 5120 + 240];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = ((i * 73L + i * 13L * i) % 65521 - 32760) / 32768f;
        }
        return samples;
    }

    private static FishAtdScorer Build(CpuBackend cpu, Dictionary<string, Tensor> weights)
    {
        FishAtdAudioEncoder audio = new(new Qwen3AsrAudioConfig
        {
            NumMelBins = 128, DownsampleHiddenSize = 3, DModel = 8, Heads = 2, FfnDim = 12, Layers = 2,
            NWindow = 50, NWindowInfer = 800, OutputDim = 8
        });
        foreach ((string key, long[] shape) in audio.ExpectedWeights())
        {
            Add("audio_encoder." + key, key, shape);
        }
        audio.LoadWeights(weights);
        Qwen35HfConfig config = new()
        {
            HiddenSize = 8, NumLayers = 1, VocabSize = 252288, NumHeads = 2, NumKvHeads = 1, HeadDim = 4,
            FullAttentionInterval = 1, LinearConvKernel = 4, LinearKeyHeadDim = 4, LinearValueHeadDim = 4,
            LinearNumKeyHeads = 1, LinearNumValueHeads = 1, PartialRotaryFactor = 0.5f
        };
        const string root = "model.language_model.";
        const string layer = root + "layers.0.";
        Tensor embedding = new(new TensorShape(config.VocabSize, 8), DType.F32);
        weights.Add(root + "embed_tokens.weight", embedding);
        embedding.AsSpan<float>().Clear();
        foreach (int id in (int[])[248070, 248071, 248076, 252221, 252227, 252229, 252230, 252231, 252232, 252233, 252234, 252235, 252236, 252237])
        {
            Fill($"id{id}", embedding.AsSpan<float>().Slice(id * 8, 8));
        }
        Add(root + "norm.weight", "outnorm", 8);
        Add(layer + "input_layernorm.weight", "inorm", 8);
        Add(layer + "post_attention_layernorm.weight", "pnorm", 8);
        Add(layer + "self_attn.q_proj.weight", "q", 16, 8);
        Add(layer + "self_attn.k_proj.weight", "k", 4, 8);
        Add(layer + "self_attn.v_proj.weight", "v", 4, 8);
        Add(layer + "self_attn.o_proj.weight", "o", 8, 8);
        Add(layer + "self_attn.q_norm.weight", "qn", 4);
        Add(layer + "self_attn.k_norm.weight", "kn", 4);
        Add(layer + "mlp.gate_proj.weight", "gate", 12, 8);
        Add(layer + "mlp.up_proj.weight", "up", 12, 8);
        Add(layer + "mlp.down_proj.weight", "down", 8, 12);
        // A 40-row cache fits only the initial prefill. The second window exercises growth.
        return new FishAtdScorer(cpu, audio, Qwen35Model.FromHuggingFace(weights, config, 40));

        void Add(string key, string seed, params long[] shape)
        {
            Tensor value = new(new TensorShape(shape), DType.F32);
            weights.Add(key, value);
            Fill(seed, value.AsSpan<float>());
        }
    }

    private static void Fill(string key, Span<float> values)
    {
        uint state = 17;
        foreach (char ch in key) state = unchecked(state * 31 + ch);
        float offset = key.EndsWith("norm.weight", StringComparison.Ordinal) || key == "ln_post.weight" ? 1f : 0f;
        for (int i = 0; i < values.Length; i++)
        {
            state = unchecked(1664525u * state + 1013904223u);
            values[i] = offset + ((int)(state >> 16) - 32768) / 131072f;
        }
    }
}
