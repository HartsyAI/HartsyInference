using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>One synthetic MoE layer in the layout the Qwen4 GGUF path builds: an F32 router, routed experts quantized with the GGUF codecs
/// into one stacked tensor per projection and split into per-expert views (<see cref="StackedExperts.Split"/>), a quantized SwiGLU shared
/// expert and its F32 sigmoid gate. <paramref name="patterns"/> distinct random matrices are quantized per projection and repeated across
/// the experts, so a large bank builds in seconds; the parity tests use one pattern per expert.</summary>
internal sealed unsafe class Qwen4MoeLayerFixture : IDisposable
{
    public const string Prefix = "model.layers.0";

    private readonly List<Tensor> _owned = [];

    public Qwen4MoeLayerFixture(int hidden, int experts, int topK, int inter, int sharedInter, DType expertType, DType downType,
        DType sharedType, int patterns, int seed, bool sharedGateScore = true)
    {
        Hidden = hidden;
        Config = new MoeConfig
        {
            NumExperts = experts,
            NumExpertsPerTok = topK,
            MoeIntermediateSize = inter,
            SharedExpertIntermediateSize = sharedInter,
            Scoring = MoeScoring.Softmax,
            NormTopKProb = true,
            GatedRoutedExperts = true,
            GatedSharedExpert = true,
            Activation = ActivationKind.Silu,
            FusedDecode = true,
        };
        Random rng = new(seed);
        string block = Prefix + ".mlp";
        Weights[block + ".gate.weight"] = Own(F32(rng, experts, hidden, 0.05f));
        StackedExperts.Split(Weights, Own(Stacked(rng, experts, inter, hidden, expertType, patterns)), block + ".experts.{0}.gate_proj.weight", experts, inter, hidden);
        StackedExperts.Split(Weights, Own(Stacked(rng, experts, inter, hidden, expertType, patterns)), block + ".experts.{0}.up_proj.weight", experts, inter, hidden);
        StackedExperts.Split(Weights, Own(Stacked(rng, experts, hidden, inter, downType, patterns)), block + ".experts.{0}.down_proj.weight", experts, hidden, inter);
        if (sharedInter > 0)
        {
            Weights[block + ".shared_expert.gate_proj.weight"] = Own(Quantized(rng, sharedInter, hidden, sharedType));
            Weights[block + ".shared_expert.up_proj.weight"] = Own(Quantized(rng, sharedInter, hidden, sharedType));
            Weights[block + ".shared_expert.down_proj.weight"] = Own(Quantized(rng, hidden, sharedInter, sharedType));
            if (sharedGateScore) Weights[block + ".shared_expert_gate.weight"] = Own(F32(rng, 1, hidden, 0.05f));
        }
    }

    public int Hidden { get; }

    public MoeConfig Config { get; }

    public Dictionary<string, Tensor> Weights { get; } = new(StringComparer.Ordinal);

    /// <summary>A block over these weights, loaded and with its weights preloaded on <paramref name="backend"/> the way the Qwen4 trunk does it:
    /// the experts grouped per projection, every other weight on its own.</summary>
    public MoeFeedForward Load(IBackend backend)
    {
        MoeFeedForward block = new(Config, Hidden, lowVram: false);
        block.LoadWeights(Weights, Prefix);
        if (!backend.Device.IsCpu)
        {
            backend.PreloadWeightGroups([.. block.EnumerateExpertGroups(), .. block.EnumerateDenseWeights().Select(static t => (IReadOnlyList<Tensor>)[t])]);
        }
        return block;
    }

    /// <summary>Random <c>[1, rows, Hidden]</c> F32 input.</summary>
    public static Tensor Input(int rows, int hidden, int seed)
    {
        Random rng = new(seed);
        Tensor x = new(new TensorShape(1, rows, hidden), DType.F32);
        Span<float> s = x.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    private Tensor Own(Tensor t)
    {
        _owned.Add(t);
        return t;
    }

    private static Tensor F32(Random rng, int rows, int cols, float scale)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        Fill(rng, t.AsSpan<float>(), scale);
        return t;
    }

    private static Tensor Quantized(Random rng, int rows, int cols, DType type)
    {
        float[] values = new float[(long)rows * cols];
        Fill(rng, values, 1f / MathF.Sqrt(cols));
        Tensor t = new(new TensorShape(rows, cols), type);
        fixed (float* src = values) GgufCodecRegistry.Get(type).QuantizeFromF32(src, (byte*)t.DataPointer, values.Length);
        return t;
    }

    /// <summary><c>[experts * rows, cols]</c> of <paramref name="type"/>: <paramref name="patterns"/> quantized matrices repeated across the experts.</summary>
    private static Tensor Stacked(Random rng, int experts, int rows, int cols, DType type, int patterns)
    {
        Tensor stacked = new(new TensorShape((long)experts * rows, cols), type);
        long bytes = Tensor.ComputeByteSize(new TensorShape(rows, cols), type);
        byte* dst = (byte*)stacked.DataPointer;
        for (int p = 0; p < Math.Min(patterns, experts); p++)
        {
            using Tensor one = Quantized(rng, rows, cols, type);
            for (int e = p; e < experts; e += patterns) Buffer.MemoryCopy(one.DataPointer, dst + e * bytes, bytes, bytes);
        }
        return stacked;
    }

    private static void Fill(Random rng, Span<float> s, float scale)
    {
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
    }

    public void Dispose()
    {
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
    }
}
