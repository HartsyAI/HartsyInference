using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Parity;

public sealed class FishThinkerSessionTests
{
    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void StreamingAudioWithTextMatchesFullSequenceAndForcedNextToken()
    {
        // NumPy F64, one causal 46-row prompt with a separate sparse output table.
        // Two text rows, audio start, 13 + 13 + 14 audio rows, audio end and two text rows.
        using CpuBackend cpu = new();
        using Fixture fixture = new(cpu);
        FishThinkerSession session = fixture.Session;
        float[] samples = FishAudioFixture.TestSignal();
        session.PrefillText([1, 2]);
        Assert.Equal(13, session.AppendPcm(samples.AsSpan(0, 16240), false));
        Assert.Equal(16, session.Position);
        Assert.True(session.AudioOpen);
        Assert.Throws<InvalidOperationException>(() => session.ForwardText([3]));
        Assert.Throws<ArgumentException>(() => session.AppendPcm([], false));
        Assert.Throws<OperationCanceledException>(() => session.AppendPcm([], true, new CancellationToken(true)));
        Assert.Equal(13, session.AppendPcm(samples.AsSpan(16000, 16240), false));
        Assert.Equal(29, session.Position);
        Assert.Equal(14, session.AppendPcm(samples.AsSpan(32000), true));
        Assert.Equal(44, session.Position);
        Assert.False(session.AudioOpen);
        Check(session.ForwardText([3, 4]), [-0.144366234f, 0.145995757f, -0.281473242f, -0.034910124f,
            0.041685059f, -0.340054068f, 0.237602809f, -0.144076908f]);
        Check(session.ForwardText([109]), [0.262352130f, 0.251577144f, 0.356294612f, 0.202910313f,
            0.231790452f, -0.237319045f, -0.200723255f, -0.143607660f]);
        Assert.Equal(47, session.Position);
        session.Reset();
        Assert.Equal(0, session.Position);

        static void Check(float[] logits, ReadOnlySpan<float> expected)
        {
            Assert.Equal(252288, logits.Length);
            for (int k = 0; k < expected.Length; k++)
            {
                Assert.InRange(MathF.Abs(logits[109 + k] - expected[k]), 0f, 1e-5f);
            }
        }
    }

    [Fact]
    public void InvalidInputsCannotAdvanceOrStrandAnOpenSegment()
    {
        using CpuBackend cpu = new();
        using Fixture fixture = new(cpu, 18);
        FishThinkerSession session = fixture.Session;
        foreach (int bad in (int[])[-1, 248070, 248071, 248076, 252288])
        {
            Assert.Throws<ArgumentException>(() => session.PrefillText([1, bad]));
        }
        Assert.Throws<ArgumentException>(() => session.ForwardText([]));
        Assert.Equal(0, session.Position);
        session.PrefillText([1, 2, 3]);
        Assert.Throws<InvalidOperationException>(() => session.AppendPcm(new float[16240], false));
        Assert.Equal(3, session.Position);
        session.Reset();
        session.PrefillText([1, 2]);
        session.AppendPcm(new float[16240], false);
        Assert.Throws<InvalidOperationException>(() => session.AppendPcm(new float[16000], true));
        Assert.True(session.AudioOpen);
        Assert.Equal(16, session.Position);
        Assert.Equal(1, session.AppendPcm(new float[240], true));
        Assert.Equal(18, session.Position);
        Assert.Throws<InvalidOperationException>(() => session.ForwardText([1]));
        session.Reset();
        session.AppendPcm(new float[240], true);
        session.AppendPcm(new float[240], true);
        Assert.Equal(6, session.Position);
    }

    [Fact]
    public void InferenceCancellationClearsBothHistories()
    {
        using CpuBackend cpu = new();
        using CancellationTokenSource stop = new();
        bool cancel = false;
        IBackend backend = ForwardingBackend.Create(cpu, hook: (_, _, _, _) =>
        {
            if (cancel) stop.Cancel();
            return false;
        });
        using Fixture fixture = new(backend);
        FishThinkerSession session = fixture.Session;
        session.PrefillText([1]);
        session.AppendPcm(new float[16240], false);
        cancel = true;
        Assert.Throws<OperationCanceledException>(() => session.AppendPcm(new float[240], true, stop.Token));
        Assert.Equal(0, session.Position);
        Assert.False(session.AudioOpen);
        cancel = false;
        Assert.Equal(1, session.AppendPcm(new float[240], true));
        Assert.Equal(3, session.Position);
        session.Dispose();
        Assert.Throws<ObjectDisposedException>(() => session.PrefillText([1]));
    }

    [Fact]
    public void RejectsUnrelatedCheckpointsBeforeReadingTensors()
    {
        using CpuBackend cpu = new();
        Dictionary<string, Tensor> weights = [];
        Assert.Throws<InvalidDataException>(() => FishThinkerSession.FromHuggingFace(cpu, "{}", weights, 128));
        Assert.Throws<ArgumentOutOfRangeException>(() => FishThinkerSession.FromHuggingFace(cpu, "{}", weights, 0));
    }

    internal sealed class Fixture : IDisposable
    {
        private readonly Dictionary<string, Tensor> _weights = [];
        public FishThinkerSession Session { get; }

        public Fixture(IBackend backend, int capacity = 128)
        {
            FishThinkerAudioEncoder audio = new(backend, new Qwen3AsrAudioConfig
            {
                NumMelBins = 128, DownsampleHiddenSize = 3, DModel = 8, Heads = 2, FfnDim = 12, Layers = 2,
                NWindow = 50, NWindowInfer = 800, OutputDim = 8
            });
            FishAudioFixture.Populate(audio.ExpectedWeights(), _weights);
            audio.LoadWeights(_weights);
            Session = new FishThinkerSession(backend, audio, Language(_weights, capacity));
        }

        public void Dispose()
        {
            Session.Dispose();
            foreach (Tensor weight in _weights.Values) weight.Dispose();
        }
    }

    private static Qwen35Model Language(Dictionary<string, Tensor> weights, int capacity)
    {
        Qwen35HfConfig config = new()
        {
            TieWordEmbeddings = false, HiddenSize = 8, NumLayers = 1, VocabSize = 252288, NumHeads = 2, NumKvHeads = 1, HeadDim = 4,
            FullAttentionInterval = 1, LinearConvKernel = 4, LinearKeyHeadDim = 4, LinearValueHeadDim = 4,
            LinearNumKeyHeads = 1, LinearNumValueHeads = 1, PartialRotaryFactor = 0.5f
        };
        const string root = "model.language_model.";
        const string layer = root + "layers.0.";
        Tensor embedding = new(new TensorShape(config.VocabSize, 8), DType.F32);
        weights.Add(root + "embed_tokens.weight", embedding);
        embedding.AsSpan<float>().Clear();
        foreach (int id in (int[])[1, 2, 3, 4, 109, 248070, 248071, 248076])
        {
            FishAudioFixture.Fill($"id{id}", embedding.AsSpan<float>().Slice(id * 8, 8));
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
        Tensor head = new(new TensorShape(config.VocabSize, 8), DType.F32);
        weights.Add("lm_head.weight", head);
        head.AsSpan<float>().Clear();
        for (int i = 109; i < 117; i++) FishAudioFixture.Fill($"head{i}", head.AsSpan<float>().Slice(i * 8, 8));
        return Qwen35Model.FromHuggingFace(weights, config, capacity);

        void Add(string key, string seed, params long[] shape)
        {
            Tensor value = new(new TensorShape(shape), DType.F32);
            weights.Add(key, value);
            FishAudioFixture.Fill(seed, value.AsSpan<float>());
        }
    }
}
