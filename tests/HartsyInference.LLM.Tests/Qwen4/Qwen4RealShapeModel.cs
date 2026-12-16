using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A Qwen4 trunk at the real 35B-A3B shapes (hidden 2048, 16 query and 2 key/value heads of 256, the real indexer, Gated DeltaNet and
/// gated residual widths, from the real header fixture) with seeded random weights, a few layers, a small vocabulary, four experts and no PLE:
/// the per-layer costs of the real model without its weights.</summary>
internal static class Qwen4RealShapeModel
{
    private const string Prefix = "model.language_model.";

    /// <summary>The real configuration cut to <paramref name="linear"/> (one entry per layer: true for Gated DeltaNet).</summary>
    internal static Qwen4Config Config(bool[] linear, int pleLayer = -1) =>
        Qwen4GgufConfig.Read(Qwen4PleRealShapeTests.LoadMetadata(), vocabSize: 512, pleTableWidth: 128) with
        {
            NumLayers = linear.Length, LinearLayers = linear, NumExperts = 4, NumExpertsPerTok = 2, PleLayers = pleLayer < 0 ? [] : [pleLayer],
        };

    /// <summary>Rows per n-gram head of the small table a real-shape PLE layer reads (the real heads hold about ten million each).</summary>
    private const int PleHeadRows = 31;

    /// <summary>The trunk on <paramref name="backend"/>; <paramref name="budget"/> overrides the indexer's token budget when above zero, and
    /// <paramref name="reservedContext"/> is the load's <see cref="Qwen4LoadOptions.ReservedContextTokens"/>. With
    /// <paramref name="fileTypes"/> the matrices take the types the GGUF loader leaves them in for a Q8_0 file: every projection Q8_0 packed,
    /// the Gated DeltaNet output projection F16 (widened by its column permutation) and its beta/alpha projections F32.</summary>
    internal static Qwen4Model Build(IBackend backend, bool[] linear, int seed = 7, int budget = 0, bool fileTypes = false,
        int reservedContext = 0, int pleLayer = -1) =>
        Build(n => LlmPlacement.Single(backend, n), linear, seed, budget, fileTypes, reservedContext: reservedContext, pleLayer: pleLayer);

    /// <summary>The trunk across the stages <paramref name="placement"/> gives for its layer count; <paramref name="vocab"/> overrides the
    /// vocabulary when above zero.</summary>
    /// <param name="pleLayer">The layer that carries the n-gram (PLE) block at its real widths, over a small table of seeded rows; -1 for
    /// none.</param>
    internal static Qwen4Model Build(Func<int, LlmPlacement> placement, bool[] linear, int seed = 7, int budget = 0, bool fileTypes = false,
        int vocab = 0, int reservedContext = 0, int pleLayer = -1)
    {
        Qwen4Config cfg = Config(linear, pleLayer);
        if (vocab > 0) cfg = cfg with { VocabSize = vocab };
        if (budget > 0) cfg = cfg with { IndexerBudget = budget };
        Random rng = new(seed);
        Dictionary<string, float[]> w = new(StringComparer.Ordinal);
        int d = cfg.HiddenSize, V = cfg.VocabSize, n = cfg.HcCount, r = cfg.HcLowRank, D = n * d;
        void Add(string key, long length, float scale)
        {
            float[] values = new float[length];
            for (long i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 2 * scale;
            w[key] = values;
        }
        Add(Prefix + "embed_tokens.weight", (long)V * d, 0.5f);
        Add("lm_head.weight", (long)V * d, 0.02f);
        void GatedResidual(string hc, bool inject)
        {
            Add(hc + "hc_norm.weight", D, 0.05f);
            Add(hc + "input_mix_weight_down.weight", (long)r * D, 0.02f);
            Add(hc + "input_mix_weight_up.weight", (long)D * r, 0.05f);
            if (inject) Add(hc + "block_inject_weight.weight", (long)n * D, 0.02f);
        }
        GatedResidual(Prefix + "hyper_connection_mixer.", false);
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            GatedResidual(p + "attn_hyper_connection.", true);
            GatedResidual(p + "mlp_hyper_connection.", true);
            if (cfg.IsLinear(i))
            {
                string la = p + "linear_attn.";
                int Hk = cfg.LinearNumKeyHeads, dk = cfg.LinearKeyHeadDim, Hv = cfg.LinearNumValueHeads, dv = cfg.LinearValueHeadDim;
                int convDim = 2 * Hk * dk + Hv * dv;
                Add(la + "in_proj_qkv.weight", (long)convDim * d, 0.02f);
                Add(la + "in_proj_z.weight", (long)Hv * dv * d, 0.02f);
                Add(la + "in_proj_b.weight", (long)Hv * d, 0.02f);
                Add(la + "in_proj_a.weight", (long)Hv * d, 0.02f);
                Add(la + "conv1d.weight", (long)convDim * cfg.LinearConvKernel, 0.3f);
                Add(la + "A_log", Hv, 0.5f);
                Add(la + "dt_bias", Hv, 0.5f);
                Add(la + "norm.weight", dv, 0.05f);
                Add(la + "out_proj.weight", (long)d * Hv * dv, 0.02f);
            }
            else
            {
                string sa = p + "self_attn.";
                int Hq = cfg.NumHeads, Hkv = cfg.NumKvHeads, hd = cfg.HeadDim;
                Add(sa + "q_proj.weight", (long)Hq * 2 * hd * d, 0.02f);
                Add(sa + "k_proj.weight", (long)Hkv * hd * d, 0.02f);
                Add(sa + "v_proj.weight", (long)Hkv * hd * d, 0.02f);
                Add(sa + "o_proj.weight", (long)d * Hq * hd, 0.02f);
                Add(sa + "q_norm.weight", hd, 0.05f);
                Add(sa + "k_norm.weight", hd, 0.05f);
                Add(sa + "indexer.index_qk_proj.weight", (long)(cfg.IndexerHeads + 1) * cfg.IndexerHeadDim * d, 0.02f);
                Add(sa + "indexer.q_layernorm.weight", cfg.IndexerHeadDim, 0.05f);
                Add(sa + "indexer.k_layernorm.weight", cfg.IndexerHeadDim, 0.05f);
            }
            string mp = p + "mlp.";
            int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, Is = cfg.SharedExpertIntermediateSize;
            Add(mp + "gate.weight", (long)E * d, 0.02f);
            Add(mp + "shared_expert.gate_proj.weight", (long)Is * d, 0.02f);
            Add(mp + "shared_expert.up_proj.weight", (long)Is * d, 0.02f);
            Add(mp + "shared_expert.down_proj.weight", (long)d * Is, 0.02f);
            Add(mp + "shared_expert_gate.weight", d, 0.02f);
            Add(mp + "experts.gate_up_proj", (long)E * 2 * I * d, 0.02f);
            Add(mp + "experts.down_proj", (long)E * d * I, 0.02f);
        }
        List<IDisposable> owned = [];
        Dictionary<string, IRowTable> rows = new(StringComparer.Ordinal);
        if (pleLayer >= 0)
        {
            string pp = Prefix + $"layers.{pleLayer}.ple.";
            int E = cfg.PleEmbedDim, heads = cfg.PleHeads, width = E / heads;
            Add(pp + "key_proj.weight", (long)D * E, 0.02f);
            Add(pp + "value_proj.weight", (long)d * E, 0.02f);
            Add(pp + "norm_key.weight", D, 0.05f);
            Add(pp + "norm_query.weight", D, 0.05f);
            Add(pp + "norm_conv.weight", D, 0.05f);
            Add(pp + "conv1d.weight", (long)D * cfg.PleConvKernel, 0.3f);
            Tensor table = new(new TensorShape(heads * PleHeadRows, width), DType.F32);
            Span<float> values = table.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
            owned.Add(table);
            HartsyInference.ModelAssets.Gguf.GgufMetadata meta = Qwen4PleRealShapeTests.LoadMetadata();
            HartsyInference.ModelAssets.Gguf.GgufMetadata small = new();
            small.Add("qwen4exp.ple.layer_multipliers", meta.TryGetValue("qwen4exp.ple.layer_multipliers",
                out object? multipliers) ? multipliers! : throw new InvalidDataException("The fixture has no multipliers."));
            small.Add("qwen4exp.ple.head_offsets", Enumerable.Range(0, heads).Select(h => (long)h * PleHeadRows).ToArray());
            small.Add("qwen4exp.ple.head_vocab_sizes", Enumerable.Repeat((long)PleHeadRows, heads).ToArray());
            rows = Qwen4GgufWeights.PleRows(small, table, cfg);
        }
        Qwen4Weights weights = Qwen4ReferenceModel.Finish(cfg, w, rows, owned);
        if (fileTypes)
        {
            Qwen4PackedQ8Tests.PackMatrices(weights, key => !key.Contains("linear_attn.out_proj", StringComparison.Ordinal)
                && !key.Contains("linear_attn.in_proj_a", StringComparison.Ordinal) && !key.Contains("linear_attn.in_proj_b", StringComparison.Ordinal));
            foreach (string key in weights.Matrices.Keys.Where(k => k.Contains("linear_attn.out_proj", StringComparison.Ordinal)).ToList())
            {
                Tensor f32 = weights.Matrices[key];
                Tensor f16 = new(f32.Shape, DType.F16);
                ReadOnlySpan<float> src = f32.AsReadOnlySpan<float>();
                Span<Half> dst = f16.AsSpan<Half>();
                for (int i = 0; i < src.Length; i++) dst[i] = (Half)src[i];
                weights.Owned.Add(f16);
                weights.Matrices[key] = f16;
            }
        }
        // Resident as the engine loads a device stage.
        return Qwen4Model.FromWeights(placement(cfg.NumLayers), weights,
            new Qwen4LoadOptions { ResidentWeights = true, PreloadExperts = true, ReservedContextTokens = reservedContext });
    }
}
