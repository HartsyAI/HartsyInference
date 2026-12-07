using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads a Qwen4 <c>qwen4_moe</c> checkpoint into <see cref="Qwen4Weights"/> with the projection matrices kept as mapped
/// safetensors views in their stored dtype — a BF16 checkpoint's matrices stay BF16, halving what the device stages and the host
/// expert runner hold versus the F32 decode <see cref="Qwen4ReferenceModel.LoadWeights"/> does. The small tensors the host code
/// reads (norms, gated-residual parameters, the indexer, the PLE projections) still decode to F32, and the PLE n-gram tables stay
/// lazy row reads, exactly as the reference load arranges them.</summary>
/// <remarks>Only the backend matrices refuse quantized storage: a block-FP8, GPTQ, NF4 or block-recipe matrix is refused by name rather
/// than silently widened, so the dtype the device sees is the dtype the checkpoint shipped. The small host tensors still dequantize
/// to F32 — they are cheap, and the host code reads F32.</remarks>
internal static class Qwen4MappedWeights
{
    /// <summary>Loads <paramref name="dir"/> across the mapped shard set. The returned <see cref="Qwen4Weights.Owned"/> holds the
    /// checkpoint and the safetensors row readers; the caller disposes them with the model.</summary>
    internal static Qwen4Weights Load(string dir, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(dir);
        string json = File.ReadAllText(Path.Combine(dir, "config.json"));
        Qwen4Config cfg = Qwen4Config.FromJson(json);
        if (adjust is not null) cfg = adjust(cfg);
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.Open(dir);
        List<IDisposable> owned = [checkpoint];
        try
        {
            Dictionary<string, string> weightMap = Qwen4ReferenceModel.ReadWeightMap(dir);
            HashSet<string> matrixSources = MatrixSources(cfg);

            // The host F32 tensors: every used, non-lazy tensor that is not a backend matrix. Quantized storage dequantizes here —
            // these are the small tensors, so the decode is cheap; the matrices never take this path.
            Dictionary<string, float[]> w = new(StringComparer.Ordinal);
            foreach (string key in weightMap.Keys)
            {
                if (!Qwen4ReferenceModel.IsUsed(key, cfg) || Qwen4ReferenceModel.IsLazy(key) || matrixSources.Contains(key)) continue;
                if (key.Contains(".mlp.experts.", StringComparison.Ordinal)) continue;
                if (!checkpoint.Weights.TryGetValue(key, out HfQuantWeight? weight))
                    throw new InvalidDataException($"The Qwen4 checkpoint's weight map names '{key}', which no safetensors file holds.");
                using Tensor f32 = checkpoint.DequantizeF32(key);
                w[key] = f32.AsReadOnlySpan<float>().ToArray();
            }

            // The backend matrices as mapped views in their stored dtype. A fused expert stack is borrowed per expert through the
            // checkpoint's stacked-source expansion, which yields the trunk's own key names.
            Dictionary<string, Tensor> matrices = new(StringComparer.Ordinal);
            matrices[Qwen4ReferenceModel.Prefix + "embed_tokens.weight"] = Borrow(checkpoint, Qwen4ReferenceModel.Prefix + "embed_tokens.weight",
                cfg.VocabSize, cfg.HiddenSize, owned);
            matrices["lm_head.weight"] = Borrow(checkpoint, "lm_head.weight", cfg.VocabSize, cfg.HiddenSize, owned);
            for (int i = 0; i < cfg.NumLayers; i++) MatricesFromCheckpoint(checkpoint, cfg, i, matrices, owned);

            // The PLE n-gram tables stay lazy: the safetensors files that hold them stay open for row reads.
            Dictionary<string, IRowTable> fileOf = new(StringComparer.Ordinal);
            foreach (IGrouping<string, KeyValuePair<string, string>> byFile in weightMap
                .Where(kv => Qwen4ReferenceModel.IsUsed(kv.Key, cfg) && Qwen4ReferenceModel.IsLazy(kv.Key))
                .GroupBy(kv => kv.Value))
            {
                SafeTensorFile file = SafeTensorFile.Open(Path.Combine(dir, byFile.Key));
                owned.Add(file);
                foreach (KeyValuePair<string, string> kv in byFile) fileOf[kv.Key] = file;
            }
            return Qwen4ReferenceModel.Assemble(cfg, w, matrices, fileOf, owned, null);
        }
        catch
        {
            // LIFO: the borrowed matrix views must die before the checkpoint mapping they view.
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
            throw;
        }
    }

    /// <summary>The HF tensor names that become backend matrices (everything else the trunk reads stays a host F32 tensor).
    /// Routed experts are not listed: any key under <c>.mlp.experts.</c> is a matrix, fused stack or per-expert tensor alike.</summary>
    private static HashSet<string> MatrixSources(Qwen4Config cfg)
    {
        HashSet<string> set = new(StringComparer.Ordinal)
        {
            Qwen4ReferenceModel.Prefix + "embed_tokens.weight",
            "lm_head.weight",
        };
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = Qwen4ReferenceModel.Prefix + $"layers.{i}.";
            string[] projections = cfg.IsLinear(i)
                ? ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "out_proj.weight"]
                : ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"];
            string head = cfg.IsLinear(i) ? p + "linear_attn." : p + "self_attn.";
            foreach (string k in projections) set.Add(head + k);
            string mp = p + "mlp.";
            set.Add(mp + "gate.weight");
            set.Add(mp + "shared_expert.gate_proj.weight");
            set.Add(mp + "shared_expert.up_proj.weight");
            set.Add(mp + "shared_expert.down_proj.weight");
            set.Add(mp + "shared_expert_gate.weight");
        }
        return set;
    }

    /// <summary>A mapped view of <paramref name="name"/> reshaped to <c>[rows, cols]</c>, owned by <paramref name="owned"/>.</summary>
    private static Tensor Borrow(HfQuantCheckpoint checkpoint, string name, int rows, int cols, List<IDisposable> owned)
    {
        if (!checkpoint.Weights.TryGetValue(name, out HfQuantWeight? weight))
            throw new InvalidDataException($"The Qwen4 checkpoint has no tensor '{name}'.");
        if (weight.Storage != HfWeightStorage.Plain)
        {
            throw new NotSupportedException($"'{name}' is stored as {weight.Storage}; the mapped Qwen4 route reads plain float "
                + "tensors (BF16, F16 or F32) and refuses quantized storage by name.");
        }
        Tensor view = checkpoint.Borrow(name).Reshape(new TensorShape(rows, cols));
        owned.Add(view);
        return view;
    }

    /// <summary>The backend matrices of layer <paramref name="i"/> as mapped views, under the trunk keys the forward reads: the fused
    /// QKV input projection split into its q/k and value parts, the attention or GDN projections as shipped, the router and shared
    /// expert, and one view per routed expert.</summary>
    private static void MatricesFromCheckpoint(HfQuantCheckpoint checkpoint, Qwen4Config cfg, int i,
        Dictionary<string, Tensor> m, List<IDisposable> owned)
    {
        int d = cfg.HiddenSize, Hv = cfg.LinearNumValueHeads, dv = cfg.LinearValueHeadDim, Hk = cfg.LinearNumKeyHeads, dk = cfg.LinearKeyHeadDim;
        string p = Qwen4ReferenceModel.Prefix + $"layers.{i}.";
        if (cfg.IsLinear(i))
        {
            string la = p + "linear_attn.";
            int qkRows = 2 * Hk * dk, valueRows = Hv * dv;
            Tensor qkv = Borrow(checkpoint, la + "in_proj_qkv.weight", qkRows + valueRows, d, owned);
            m[la + "in_proj_qk.weight"] = RowView(qkv, 0, qkRows, owned);
            m[la + "in_proj_v.weight"] = RowView(qkv, qkRows, valueRows, owned);
            m[la + "in_proj_z.weight"] = Borrow(checkpoint, la + "in_proj_z.weight", valueRows, d, owned);
            m[la + "in_proj_b.weight"] = Borrow(checkpoint, la + "in_proj_b.weight", Hv, d, owned);
            m[la + "in_proj_a.weight"] = Borrow(checkpoint, la + "in_proj_a.weight", Hv, d, owned);
            m[la + "out_proj.weight"] = Borrow(checkpoint, la + "out_proj.weight", d, valueRows, owned);
        }
        else
        {
            string sa = p + "self_attn.";
            m[sa + "q_proj.weight"] = Borrow(checkpoint, sa + "q_proj.weight", cfg.NumHeads * 2 * cfg.HeadDim, d, owned);
            m[sa + "k_proj.weight"] = Borrow(checkpoint, sa + "k_proj.weight", cfg.NumKvHeads * cfg.HeadDim, d, owned);
            m[sa + "v_proj.weight"] = Borrow(checkpoint, sa + "v_proj.weight", cfg.NumKvHeads * cfg.HeadDim, d, owned);
            m[sa + "o_proj.weight"] = Borrow(checkpoint, sa + "o_proj.weight", d, cfg.NumHeads * cfg.HeadDim, owned);
        }
        string mp = p + "mlp.";
        int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, Is = cfg.SharedExpertIntermediateSize;
        m[mp + "gate.weight"] = Borrow(checkpoint, mp + "gate.weight", E, d, owned);
        if (Is > 0)
        {
            m[mp + "shared_expert.gate_proj.weight"] = Borrow(checkpoint, mp + "shared_expert.gate_proj.weight", Is, d, owned);
            m[mp + "shared_expert.up_proj.weight"] = Borrow(checkpoint, mp + "shared_expert.up_proj.weight", Is, d, owned);
            m[mp + "shared_expert.down_proj.weight"] = Borrow(checkpoint, mp + "shared_expert.down_proj.weight", d, Is, owned);
            m[mp + "shared_expert_gate.weight"] = Borrow(checkpoint, mp + "shared_expert_gate.weight", 1, d, owned);
        }
        for (int e = 0; e < E; e++)
        {
            m[mp + $"experts.{e}.gate_proj.weight"] = Borrow(checkpoint, mp + $"experts.{e}.gate_proj.weight", I, d, owned);
            m[mp + $"experts.{e}.up_proj.weight"] = Borrow(checkpoint, mp + $"experts.{e}.up_proj.weight", I, d, owned);
            m[mp + $"experts.{e}.down_proj.weight"] = Borrow(checkpoint, mp + $"experts.{e}.down_proj.weight", d, I, owned);
        }
    }

    /// <summary>Rows <c>[first, first + count)</c> of a mapped matrix as a view, owned by <paramref name="owned"/>.</summary>
    private static Tensor RowView(Tensor matrix, long first, long count, List<IDisposable> owned)
    {
        Tensor view = matrix.SliceRows(first, count);
        owned.Add(view);
        return view;
    }
}
