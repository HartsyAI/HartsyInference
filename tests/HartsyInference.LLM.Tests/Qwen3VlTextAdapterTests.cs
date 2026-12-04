using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The Qwen3-VL text overlay (vocabulary cut, replaced embedding rows, LoRA as unmerged adjuncts) on the tiny Qwen3-VL fixture, against
/// the same model with each delta merged by hand in F32 (<c>W + scale·B·A</c>) and the rows written by hand. The B factors are random, so a
/// dropped delta shows (PEFT initialises B to zero, which would pass vacuously). Also the session's mark and rewind.</summary>
public sealed unsafe class Qwen3VlTextAdapterTests : IDisposable
{
    private const double Bound = 1e-5;
    private const float Scale = 2f;
    private const int Rank = 3;
    private readonly SafeTensorsLoader _weights = new();
    private readonly SafeTensorsLoader _expected = new();
    private readonly Qwen3VlConfig _config;
    private readonly CpuBackend _backend = new();

    public Qwen3VlTextAdapterTests()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
        _config = Qwen3VlConfig.FromFile(Path.Combine(dir, "config.json"));
        _weights.Load(Path.Combine(dir, "model.safetensors"));
        _expected.Load(Path.Combine(dir, "expected.safetensors"));
    }

    public static TheoryData<string[]> Targets => new()
    {
        { ["layers.0.self_attn.q_proj.weight"] },
        { ["layers.1.self_attn.k_proj.weight"] },
        { ["layers.2.self_attn.v_proj.weight"] },
        { ["layers.3.self_attn.o_proj.weight"] },
        { [Qwen3VlTextAdapter.LmHeadKey] },
        {
            [.. Enumerable.Range(0, 6).SelectMany(l => new[] { "q", "k", "v", "o" }.Select(p => $"layers.{l}.self_attn.{p}_proj.weight")),
                Qwen3VlTextAdapter.LmHeadKey]
        },
    };

    [Theory]
    [MemberData(nameof(Targets))]
    public void Adjunct_MatchesAnF32Merge(string[] targets)
    {
        Random random = new(targets.Length * 7919 + targets[0].Length);
        Dictionary<string, (float[] A, float[] B, int Out, int In)> factors = [];
        foreach (string key in targets)
        {
            Tensor w = _weights.GetTensor(FullKey(key));
            int outF = (int)w.Shape[0], inF = (int)w.Shape[1];
            factors[key] = (RandomArray(random, Rank * inF, 0.2f), RandomArray(random, outF * Rank, 0.2f), outF, inF);
        }
        Dictionary<string, Tensor> merged = Weights();
        List<Tensor> owned = [];
        foreach ((string key, (float[] a, float[] b, int outF, int inF)) in factors)
        {
            float[] w = ToFloats(merged[FullKey(key)]);
            for (int o = 0; o < outF; o++)
                for (int i = 0; i < inF; i++)
                {
                    float delta = 0;
                    for (int r = 0; r < Rank; r++) delta += b[o * Rank + r] * a[r * inF + i];
                    w[o * inF + i] += Scale * delta;
                }
            merged[FullKey(key)] = Owned(owned, w, outF, inF);
        }
        Qwen3VlTextAdapter adapter = new()
        {
            Deltas = factors.ToDictionary(kv => kv.Key, kv => new LowRankAdjunctTerm
            {
                Down = Owned([], kv.Value.A, Rank, kv.Value.In), Up = Owned([], kv.Value.B, kv.Value.Out, Rank), Scale = Scale,
            }),
        };
        using Qwen3VlTextDecoder withAdapter = Qwen3VlTextDecoder.FromWeights(Weights(), _config, _backend, adapter: adapter);
        using Qwen3VlTextDecoder reference = Qwen3VlTextDecoder.FromWeights(merged, _config, _backend);
        try
        {
            (float[] logits, float[] hidden, float[] decode) = Run(withAdapter);
            (float[] wantLogits, float[] wantHidden, float[] wantDecode) = Run(reference);
            AssertClose("prefill logits", wantLogits, logits);
            AssertClose("captured rows", wantHidden, hidden);
            AssertClose("decode-step logits", wantDecode, decode);
            // And the delta is not a no-op: the base model's logits differ.
            using Qwen3VlTextDecoder plain = Qwen3VlTextDecoder.FromWeights(Weights(), _config, _backend);
            Assert.True(RelRms(Run(plain).Logits, logits) > 1e-3, "the adapter changed nothing");
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
        }
    }

    [Fact]
    public void VocabularyCut_DropsTheRowsPastIt()
    {
        // A planted maximum in a head row past the cut would win the argmax if the cut were not applied.
        const int Cut = 300;
        Dictionary<string, Tensor> weights = Weights();
        float[] head = ToFloats(weights[Qwen3VlTextAdapter.LmHeadKey]);
        int hidden = _config.Text.HiddenSize;
        List<Tensor> owned = [];
        try
        {
            for (int i = 0; i < hidden; i++) head[310 * hidden + i] = 50f;
            weights[Qwen3VlTextAdapter.LmHeadKey] = Owned(owned, head, _config.Text.VocabSize, hidden);
            using Qwen3VlTextDecoder uncut = Qwen3VlTextDecoder.FromWeights(weights, _config, _backend);
            using Qwen3VlTextDecoder cut = Qwen3VlTextDecoder.FromWeights(weights, _config, _backend, adapter: new Qwen3VlTextAdapter { VocabSize = Cut });
            Assert.Equal(Cut, cut.Config.Text.VocabSize);
            int[] ids = [1, 2, 3, 4, 5];
            using Qwen3VlDecodeSession a = new(uncut, _backend);
            using Qwen3VlDecodeSession b = new(cut, _backend);
            float[] full = a.ForwardLogits(ids, []);
            float[] small = b.ForwardLogits(ids, []);
            Assert.Equal(310, ArgMax(full));
            Assert.Equal(Cut, small.Length);
            AssertClose("kept logits", full[..Cut], small);
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
        }
    }

    [Fact]
    public void ReplacedRows_TakeTheStoredDtype()
    {
        // A BF16 embedding keeps BF16 replacement rows (PEFT casts its delta to the weight); the head rows stay.
        int hidden = _config.Text.HiddenSize;
        Dictionary<string, Tensor> weights = Weights();
        List<Tensor> owned = [];
        try
        {
            string embedKey = "model.language_model.embed_tokens.weight";
            float[] embed = ToFloats(weights[embedKey]);
            Tensor bf16 = new(new TensorShape(_config.Text.VocabSize, hidden), DType.BF16);
            owned.Add(bf16);
            ushort* bits = (ushort*)bf16.DataPointer;
            for (int i = 0; i < embed.Length; i++) bits[i] = BFloat16Bits.FromFloat(embed[i]);
            weights[embedKey] = bf16;
            float[] rows = RandomArray(new Random(5), 2 * hidden, 1f);
            using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.FromWeights(weights, _config, _backend,
                adapter: new Qwen3VlTextAdapter { ReplacedTokenIds = [7, 250], ReplacedTokenRows = rows });
            Tensor gathered = new(new TensorShape(1, 3, hidden), DType.F32);
            owned.Add(gathered);
            decoder.Model.EmbedLookup(gathered, [7, 250, 9]);
            ReadOnlySpan<float> got = gathered.AsReadOnlySpan<float>();
            for (int i = 0; i < hidden; i++)
            {
                Assert.Equal(BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(rows[i])), got[i]);
                Assert.Equal(BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(rows[hidden + i])), got[hidden + i]);
                Assert.Equal(BFloat16Bits.ToFloat(bits[9 * hidden + i]), got[2 * hidden + i]);
            }
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
        }
    }

    [Theory]
    [InlineData("layers.9.self_attn.q_proj.weight")]      // a projection the checkpoint lacks
    [InlineData("embed_tokens.weight")]                    // a weight no projection multiplies by
    [InlineData("layers.0.input_layernorm.weight")]
    [InlineData("layers.0.self_attn.qkv.weight")]
    public void DeltaOnAWeightItCannotReach_IsRefused(string key)
    {
        Qwen3VlTextAdapter adapter = new()
        {
            Deltas = new Dictionary<string, LowRankAdjunctTerm>
            {
                [key] = new() { Down = new Tensor(new TensorShape(1, 64), DType.F32), Up = new Tensor(new TensorShape(64, 1), DType.F32), Scale = 1 },
            },
        };
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => Qwen3VlTextDecoder.FromWeights(Weights(), _config, _backend, adapter: adapter));
        Assert.Contains(key, error.Message);
    }

    [Fact]
    public void StaleMark_IsRefused()
    {
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.FromWeights(Weights(), _config, _backend);
        using Qwen3VlDecodeSession session = new(decoder, _backend);
        session.ForwardLogits([11, 12], []);
        Qwen3VlSessionMark early = session.Mark();
        session.ForwardLogits([13, 14, 15], []);
        Qwen3VlSessionMark late = session.Mark();
        session.Rewind(early);
        session.ForwardLogits([16, 17, 18, 19], []);
        // The late mark named tokens 13-15, which a rewind replaced; its length still fits, so only the epoch tells.
        Assert.Throws<ArgumentOutOfRangeException>(() => session.Rewind(late));
        Qwen3VlSessionMark current = session.Mark();
        session.Reset();
        Assert.Throws<ArgumentOutOfRangeException>(() => session.Rewind(current));
        Assert.Throws<ArgumentOutOfRangeException>(() => session.Rewind(early));
        Assert.Equal(0, session.Length);
    }

    [Fact]
    public void Rewind_ThenForward_MatchesAFreshStream()
    {
        using Qwen3VlTextDecoder decoder = Qwen3VlTextDecoder.FromWeights(Weights(), _config, _backend);
        int[] a = [11, 12, 13, 14], b = [21, 22, 23], c = [31, 32];
        using Qwen3VlDecodeSession rewound = new(decoder, _backend, new Qwen3VlSessionOptions(InitialCapacity: 2, CaptureHiddenState: 4));
        rewound.ForwardLogits(a, []);
        Qwen3VlSessionMark mark = rewound.Mark();
        rewound.ForwardLogits(b, []);
        rewound.Rewind(mark);
        Assert.Equal(a.Length, rewound.Length);
        Assert.Equal(mark.Position, rewound.Position);
        float[] got = rewound.ForwardLogits(c, []);
        using Qwen3VlDecodeSession fresh = new(decoder, _backend, new Qwen3VlSessionOptions(CaptureHiddenState: 4));
        fresh.ForwardLogits(a, []);
        float[] want = fresh.ForwardLogits(c, []);
        AssertClose("logits after rewind", want, got);
        AssertClose("rows after rewind", fresh.CapturedHiddenStates(0, 6), rewound.CapturedHiddenStates(0, 6));
        rewound.Reset();
        Assert.Equal(0, rewound.Length);
        AssertClose("logits after reset", fresh.CapturedHiddenStates(0, 4), Capture(rewound, a));
    }

    public void Dispose()
    {
        _backend.Dispose();
        _weights.Dispose();
        _expected.Dispose();
    }

    private static float[] Capture(Qwen3VlDecodeSession session, int[] ids)
    {
        session.ForwardLogits(ids, []);
        return session.CapturedHiddenStates(0, ids.Length);
    }

    /// <summary>Prefill logits and captured rows over the fixture prompt (with its vision), then one decode step's logits.</summary>
    private (float[] Logits, float[] Hidden, float[] Decode) Run(Qwen3VlTextDecoder decoder)
    {
        int[] ids = Ints("input_ids");
        using Qwen3VlDecodeSession session = new(decoder, _backend, new Qwen3VlSessionOptions(CaptureHiddenState: 4));
        float[] logits = session.ForwardLogits(ids, Visuals());
        float[] hidden = session.CapturedHiddenStates(0, ids.Length);
        float[] decode = session.ForwardLogits([ArgMax(logits)], []);
        return (logits, hidden, decode);
    }

    private Dictionary<string, Tensor> Weights()
    {
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
        foreach (string name in _weights.Descriptors.Keys) w[name] = _weights.GetTensor(name);
        return w;
    }

    private static string FullKey(string key) => key == Qwen3VlTextAdapter.LmHeadKey ? key : "model.language_model." + key;

    private Qwen3VlVisualFeatures[] Visuals()
    {
        Tensor image = _expected.GetTensor("image_embeds"), video = _expected.GetTensor("video_embeds");
        int hidden = _config.Text.HiddenSize;
        Tensor[] imageDeep = [.. Enumerable.Range(0, _config.DeepstackLayers).Select(k => _expected.GetTensor($"image_deepstack_{k}"))];
        Tensor[] videoDeep = [.. Enumerable.Range(0, _config.DeepstackLayers).Select(k => _expected.GetTensor($"video_deepstack_{k}"))];
        return
        [
            new(image, imageDeep, 2, 3),
            new(Rows(video, 0, 4, hidden), [.. videoDeep.Select(d => Rows(d, 0, 4, hidden))], 2, 2),
            new(Rows(video, 4, 4, hidden), [.. videoDeep.Select(d => Rows(d, 4, 4, hidden))], 2, 2),
        ];
    }

    private static Tensor Rows(Tensor source, int first, int count, int width) =>
        new((float*)source.DataPointer + (long)first * width, new TensorShape(count, width), DType.F32, source.Device);

    private int[] Ints(string name)
    {
        Tensor t = _expected.GetTensor(name);
        return new ReadOnlySpan<int>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static float[] ToFloats(Tensor t)
    {
        using Tensor f = t.CastTo(DType.F32);
        return f.AsReadOnlySpan<float>().ToArray();
    }

    private static Tensor Owned(List<Tensor> owned, float[] values, int rows, int cols)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        owned.Add(t);
        return t;
    }

    private static float[] RandomArray(Random random, int n, float scale) =>
        [.. Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale)];

    private static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    private static double RelRms(float[] expected, float[] actual)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static void AssertClose(string what, float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double rel = RelRms(expected, actual);
        Console.WriteLine($"[Qwen3VlTextAdapter] {what}: relRMS {rel:E3} (bound {Bound:E0})");
        Assert.True(rel <= Bound, $"{what}: relRMS {rel:E3} exceeds {Bound:E0}");
    }
}
