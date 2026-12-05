using HartsyInference.LLM.Transformer;
using HartsyInference.Core.Tensors;
using System.Text.Json;
using HartsyInference.LLM.Transformer.Mhc;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Qwen4-35B-A3B text trunk, CPU reference (phase 1). Float arrays, F32 arithmetic, no backend: it follows
/// <c>modeling_qwen4_moe.py</c> at transformers c7dbc44 line by line so that the engine's Qwen4 path has a fixed
/// target to match. Scope: the 4-stream gated residual, Gated DeltaNet and causal attention layers with the sparse indexer, the MoE
/// with its shared expert, and the final mixer. The per-layer n-gram embedding (PLE) is built
/// (<see cref="Qwen4PleLayer"/>). Not in scope here (refused or skipped by name): the sparse attention indexer (its budget must cover the
/// sequence) and the MTP layer (skipped).
/// </summary>
public sealed partial class Qwen4ReferenceModel : IDisposable
{
    private const string Prefix = "model.language_model.";

    private readonly Qwen4Config _cfg;
    private readonly Dictionary<string, float[]> _w;
    private readonly int _d, _n, _D, _r, _V;

    private readonly Dictionary<int, Qwen4PleLayer> _ple;
    private readonly List<IDisposable> _owned;

    private Qwen4ReferenceModel(Qwen4Config cfg, Dictionary<string, float[]> w, Dictionary<int, Qwen4PleLayer> ple, List<IDisposable> owned)
    {
        _cfg = cfg;
        _w = w;
        _ple = ple;
        _owned = owned;
        _d = cfg.HiddenSize;
        _n = cfg.HcCount;
        _D = _n * _d;
        _r = cfg.HcLowRank;
        _V = cfg.VocabSize;
    }

    /// <summary>Loads a Qwen4 checkpoint directory (<c>config.json</c> plus shards and an index), converting every tensor to F32.</summary>
    /// <exception cref="InvalidDataException">The config asks for a feature this reference does not build, or a needed tensor is missing.</exception>
    /// <param name="adjust">Optional change to the parsed config, for negative controls that flip one formula; production callers pass null.</param>
    /// <param name="loraAdapters">LoRA adapters requested on top of the checkpoint. Refused by name: the Qwen4 route has no adapter path.</param>
    public static Qwen4ReferenceModel Load(string dir, Func<Qwen4Config, Qwen4Config>? adjust = null, IReadOnlyCollection<string>? loraAdapters = null)
    {
        Qwen4Weights loaded = LoadWeights(dir, adjust, loraAdapters);
        return new Qwen4ReferenceModel(loaded.Config, loaded.Weights, loaded.Ple, loaded.Owned);
    }

    /// <summary>Refuses a LoRA request by name. The Qwen4 trunk has no PEFT application (see docs/Checklists/MODEL_STATUS_LLM.md, Qwen4 LoRA scope).</summary>
    /// <exception cref="NotSupportedException">One or more adapters were requested.</exception>
    internal static void RefuseLora(IReadOnlyCollection<string>? loraAdapters)
    {
        if (loraAdapters is { Count: > 0 })
            throw new NotSupportedException($"LoRA is not built for Qwen4 (qwen4_moe): the trunk has no adapter path. Requested: {string.Join(", ", loraAdapters)}. "
                + "Load the base checkpoint without adapters.");
    }

    /// <summary>Reads a checkpoint into F32 tensors and the PLE layers, shared by the reference and the engine model. The returned
    /// <see cref="Qwen4Weights.Owned"/> files are disposed by the caller. A block-FP8 or ModelOpt NVFP4 weight is decoded to F32 here
    /// (see <see cref="Qwen4QuantizedWeights"/>); the trunk reads F32 only.</summary>
    internal static Qwen4Weights LoadWeights(string dir, Func<Qwen4Config, Qwen4Config>? adjust, IReadOnlyCollection<string>? loraAdapters = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(dir);
        RefuseLora(loraAdapters);
        string json = File.ReadAllText(Path.Combine(dir, "config.json"));
        Qwen4Config cfg = Qwen4Config.FromJson(json);
        if (adjust is not null) cfg = adjust(cfg);
        (int blockRows, int blockCols) = Qwen4Config.Fp8WeightBlock(json);
        Dictionary<string, string> weightMap = ReadWeightMap(dir);
        List<IDisposable> owned = [];
        try
        {
            // Files stay open: the n-gram table is read by row on demand, so its shards must outlive Load.
            Dictionary<string, IRowTable> fileOf = new(StringComparer.Ordinal);
            Dictionary<string, SafeTensorFile> tensorFile = new(StringComparer.Ordinal);
            List<(string Key, string Dtype)> plain = [];
            foreach (IGrouping<string, KeyValuePair<string, string>> byFile in weightMap.GroupBy(kv => kv.Value))
            {
                SafeTensorFile file = SafeTensorFile.Open(Path.Combine(dir, byFile.Key));
                owned.Add(file);
                foreach (KeyValuePair<string, string> kv in byFile)
                {
                    if (!IsUsed(kv.Key, cfg)) continue;
                    fileOf[kv.Key] = file;
                    tensorFile[kv.Key] = file;
                    if (IsLazy(kv.Key)) continue;
                    plain.Add((kv.Key, file.DtypeOf(kv.Key)));
                }
            }

            // The companions a quantized weight reads with it are not weights of their own.
            HashSet<string> companions = new(StringComparer.Ordinal);
            foreach ((string key, string dtype) in plain)
            {
                if (!key.EndsWith(".weight", StringComparison.Ordinal)) continue;
                if (dtype == Qwen4QuantizedWeights.Fp8Dtype) companions.Add(key + Qwen4QuantizedWeights.Fp8ScaleSuffix);
                else if (dtype == Qwen4QuantizedWeights.Nvfp4PackedDtype)
                {
                    companions.Add(key + Qwen4QuantizedWeights.Nvfp4ScaleSuffix);
                    companions.Add(key + Qwen4QuantizedWeights.Nvfp4GlobalSuffix);
                }
            }

            Dictionary<string, float[]> w = new(StringComparer.Ordinal);
            foreach ((string key, string dtype) in plain)
            {
                if (companions.Contains(key)) continue;
                if (dtype == Qwen4QuantizedWeights.Fp8Dtype && key.EndsWith(".weight", StringComparison.Ordinal))
                    w[key] = Qwen4QuantizedWeights.ReadFp8Block(tensorFile, key, blockRows, blockCols);
                else if (dtype == Qwen4QuantizedWeights.Nvfp4PackedDtype && key.EndsWith(".weight", StringComparison.Ordinal))
                    w[key] = Qwen4QuantizedWeights.ReadNvfp4(tensorFile, key);
                else if (dtype == Qwen4QuantizedWeights.Fp8Dtype)
                    throw new InvalidDataException($"Tensor '{key}' is F8_E4M3 but not a weight matrix; the Qwen4 reader decodes only '*.weight' F8 tensors.");
                else
                    w[key] = tensorFile[key].ReadF32(key, out _);
            }
            return Finish(cfg, w, fileOf, owned);
        }
        catch
        {
            foreach (IDisposable d in owned) d.Dispose();
            throw;
        }
    }

    /// <summary>Checks the HF-named F32 tensors a Qwen4 trunk reads, fuses the experts and builds the PLE layers. Shared by the safetensors
    /// reader and the GGUF reader (<see cref="Qwen4GgufWeights"/>), so both feed the trunk through one path.</summary>
    internal static Qwen4Weights Finish(Qwen4Config cfg, Dictionary<string, float[]> w, Dictionary<string, IRowTable> fileOf, List<IDisposable> owned)
    {
        foreach (string key in RequiredKeys(cfg))
        {
            if (!w.ContainsKey(key)) throw new InvalidDataException($"The Qwen4 checkpoint has no tensor '{key}'.");
        }
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            FuseExperts(w, cfg, i);
        }
        Dictionary<string, Tensor> matrices = new(StringComparer.Ordinal);
        int vocab = cfg.VocabSize, d = cfg.HiddenSize;
        matrices[Prefix + "embed_tokens.weight"] = Matrix(w[Prefix + "embed_tokens.weight"], vocab, d, owned);
        matrices["lm_head.weight"] = Matrix(w["lm_head.weight"], vocab, d, owned);
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            MatricesFromFloats(w, cfg, i, matrices, owned);
        }
        return Assemble(cfg, w, matrices, fileOf, owned, null);
    }

    /// <summary>Builds the trunk's weights from the host floats and the matrices already prepared: the PLE layers, which read their
    /// projections from <paramref name="w"/> and the n-gram table from <paramref name="fileOf"/>.</summary>
    internal static Qwen4Weights Assemble(Qwen4Config cfg, Dictionary<string, float[]> w, Dictionary<string, Tensor> matrices,
        Dictionary<string, IRowTable> fileOf, List<IDisposable> owned, int[]? valueHeadOrder)
    {
        Dictionary<int, Qwen4PleLayer> ple = [];
        foreach (int layer in cfg.PleLayers)
        {
            ple[layer] = Qwen4PleLayer.Create(cfg, layer, w, fileOf);
        }
        return new Qwen4Weights(cfg, w, matrices, ple, owned, valueHeadOrder);
    }

    /// <summary>An F32 matrix copied from <paramref name="values"/>, owned by <paramref name="owned"/>.</summary>
    internal static Tensor Matrix(float[] values, int rows, int cols, List<IDisposable> owned)
    {
        Tensor t = HostMath.Tensor(values.AsSpan(0, rows * cols), rows, cols);
        owned.Add(t);
        return t;
    }

    /// <summary>The backend matrices of layer <paramref name="i"/>, copied from its host floats: the HF names the trunk multiplies,
    /// with the input projection split into its q/k and value parts and the fused experts split per expert.</summary>
    private static void MatricesFromFloats(Dictionary<string, float[]> w, Qwen4Config cfg, int i, Dictionary<string, Tensor> m, List<IDisposable> owned)
    {
        int d = cfg.HiddenSize, Hv = cfg.LinearNumValueHeads, dv = cfg.LinearValueHeadDim, Hk = cfg.LinearNumKeyHeads, dk = cfg.LinearKeyHeadDim;
        string p = Prefix + $"layers.{i}.";
        if (cfg.IsLinear(i))
        {
            string la = p + "linear_attn.";
            int qkRows = 2 * Hk * dk, valueRows = Hv * dv;
            float[] qkv = w[la + "in_proj_qkv.weight"];
            m[la + "in_proj_qk.weight"] = Matrix(qkv, qkRows, d, owned);
            m[la + "in_proj_v.weight"] = Matrix(qkv.AsSpan(qkRows * d).ToArray(), valueRows, d, owned);
            m[la + "in_proj_z.weight"] = Matrix(w[la + "in_proj_z.weight"], valueRows, d, owned);
            m[la + "in_proj_b.weight"] = Matrix(w[la + "in_proj_b.weight"], Hv, d, owned);
            m[la + "in_proj_a.weight"] = Matrix(w[la + "in_proj_a.weight"], Hv, d, owned);
            m[la + "out_proj.weight"] = Matrix(w[la + "out_proj.weight"], d, valueRows, owned);
        }
        else
        {
            string sa = p + "self_attn.";
            m[sa + "q_proj.weight"] = Matrix(w[sa + "q_proj.weight"], cfg.NumHeads * 2 * cfg.HeadDim, d, owned);
            m[sa + "k_proj.weight"] = Matrix(w[sa + "k_proj.weight"], cfg.NumKvHeads * cfg.HeadDim, d, owned);
            m[sa + "v_proj.weight"] = Matrix(w[sa + "v_proj.weight"], cfg.NumKvHeads * cfg.HeadDim, d, owned);
            m[sa + "o_proj.weight"] = Matrix(w[sa + "o_proj.weight"], d, cfg.NumHeads * cfg.HeadDim, owned);
        }
        string mp = p + "mlp.";
        int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, Is = cfg.SharedExpertIntermediateSize;
        m[mp + "gate.weight"] = Matrix(w[mp + "gate.weight"], E, d, owned);
        if (Is > 0)
        {
            m[mp + "shared_expert.gate_proj.weight"] = Matrix(w[mp + "shared_expert.gate_proj.weight"], Is, d, owned);
            m[mp + "shared_expert.up_proj.weight"] = Matrix(w[mp + "shared_expert.up_proj.weight"], Is, d, owned);
            m[mp + "shared_expert.down_proj.weight"] = Matrix(w[mp + "shared_expert.down_proj.weight"], d, Is, owned);
            m[mp + "shared_expert_gate.weight"] = Matrix(w[mp + "shared_expert_gate.weight"], 1, d, owned);
        }
        float[] gateUp = w[mp + "experts.gate_up_proj"], down = w[mp + "experts.down_proj"];
        for (int e = 0; e < E; e++)
        {
            m[mp + $"experts.{e}.gate_proj.weight"] = Matrix(gateUp.AsSpan(e * 2 * I * d, I * d).ToArray(), I, d, owned);
            m[mp + $"experts.{e}.up_proj.weight"] = Matrix(gateUp.AsSpan(e * 2 * I * d + I * d, I * d).ToArray(), I, d, owned);
            m[mp + $"experts.{e}.down_proj.weight"] = Matrix(down.AsSpan(e * d * I, d * I).ToArray(), d, I, owned);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (IDisposable d in _owned) d.Dispose();
        _owned.Clear();
    }

    /// <summary>The n-gram table shards and the I64 hash buffers: read by <see cref="Qwen4PleLayer"/> on demand, never eagerly as F32.</summary>
    private static bool IsLazy(string key) => key.Contains(".ple.ple_embedding.", StringComparison.Ordinal);

    /// <summary>Runs the trunk over <paramref name="ids"/> and returns the logits, <c>[seq, vocab]</c> row-major.</summary>
    public float[] Logits(int[] ids) => Run(ids, null);

    /// <summary>Runs the trunk and returns the residual stream after each decoder layer, <c>[seq, hc * hidden]</c> each.</summary>
    public float[][] Streams(int[] ids)
    {
        List<float[]> streams = [];
        Run(ids, streams);
        return [.. streams];
    }

    private float[] Run(int[] ids, List<float[]>? streams)
    {
        int T = ids.Length;
        float[] x = new float[T * _D];
        float[] embed = _w[Prefix + "embed_tokens.weight"];
        for (int t = 0; t < T; t++)
        {
            int id = ids[t];
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
            for (int g = 0; g < _n; g++)
                Array.Copy(embed, id * _d, x, t * _D + g * _d, _d);
        }

        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            if (_ple.TryGetValue(i, out Qwen4PleLayer? ple))
            {
                // The n-gram embedding is added to the stream before the attention sublayer (decoder layer forward).
                float[] delta = ple.Forward(x, ids);
                for (int e = 0; e < x.Length; e++) x[e] += delta[e];
            }
            string hcA = p + "attn_hyper_connection.", hcM = p + "mlp_hyper_connection.";

            // Attention (or Gated DeltaNet) sublayer behind the attention gated residual.
            GatedOut attn = GatedResidual(x, T, hcA, withInject: true);
            float[] sub = _cfg.IsLinear(i) ? GatedDeltaNet(attn.Mixed, T, i) : Attention(attn.Mixed, T, i);
            x = Write(x, attn.Inject!, sub, T);

            // MoE sublayer behind the mlp gated residual.
            GatedOut mlp = GatedResidual(x, T, hcM, withInject: true);
            float[] ffn = Moe(mlp.Mixed, T, i);
            x = Write(x, mlp.Inject!, ffn, T);

            streams?.Add((float[])x.Clone());
        }

        GatedOut final = GatedResidual(x, T, Prefix + "hyper_connection_mixer.", withInject: false);
        float[] lmHead = _w["lm_head.weight"];
        float[] logits = new float[T * _V];
        for (int t = 0; t < T; t++)
            MatVecRows(lmHead, _V, _d, final.Mixed.AsSpan(t * _d, _d), logits.AsSpan(t * _V, _V));
        return logits;
    }

    private readonly record struct GatedOut(float[] Mixed, float[]? Inject);

    /// <summary>The gated residual's read side: group-normalized stream, low-rank per-element gate, mean over the streams.
    /// Returns the sublayer input <c>[seq, d]</c> and, when <paramref name="withInject"/>, the per-stream write weights <c>[seq, n]</c>.</summary>
    private GatedOut GatedResidual(float[] x, int T, string hc, bool withInject)
    {
        float[] hcNorm = _w[hc + "hc_norm.weight"];
        float[] down = _w[hc + "input_mix_weight_down.weight"];   // [r, D]
        float[] up = _w[hc + "input_mix_weight_up.weight"];       // [D, r]
        float[] injW = withInject ? _w[hc + "block_inject_weight.weight"] : [];  // [n, D]
        float[] mixed = new float[T * _d];
        float[]? inject = withInject ? new float[T * _n] : null;
        float[] scratch = new float[GatedResidualHost.ScratchLength(_n, _d, _r)];   // allocated once per call, reused per token
        for (int t = 0; t < T; t++)
        {
            GatedResidualHost.Read(x.AsSpan(t * _D, _D), _n, _d, _r, _cfg.RmsNormEps, hcNorm, down, up, injW,
                mixed.AsSpan(t * _d, _d), inject is null ? [] : inject.AsSpan(t * _n, _n), scratch);
        }
        return new GatedOut(mixed, inject);
    }

    /// <summary>The gated residual's write side: <c>x[g] + inject[g] * sub</c> for every stream g.</summary>
    private float[] Write(float[] x, float[] inject, float[] sub, int T)
    {
        float[] y = new float[T * _D];
        for (int t = 0; t < T; t++)
            GatedResidualHost.Write(x.AsSpan(t * _D, _D), inject.AsSpan(t * _n, _n), sub.AsSpan(t * _d, _d), _n, _d, y.AsSpan(t * _D, _D));
        return y;
    }

    /// <summary>Gated DeltaNet layer: fused QKV, causal depthwise conv with SiLU, L2-normed q and k, the delta rule per token,
    /// gated RMSNorm with a sigmoid gate, and the output projection (<c>Qwen4MoeTextGatedDeltaNet.forward</c>).</summary>
    private float[] GatedDeltaNet(float[] h, int T, int layer)
    {
        string la = Prefix + $"layers.{layer}.linear_attn.";
        int Hk = _cfg.LinearNumKeyHeads, Hv = _cfg.LinearNumValueHeads, dk = _cfg.LinearKeyHeadDim, dv = _cfg.LinearValueHeadDim;
        int keyDim = Hk * dk, valueDim = Hv * dv, convDim = keyDim * 2 + valueDim, K = _cfg.LinearConvKernel;
        float[] qkvProj = _w[la + "in_proj_qkv.weight"];   // [convDim, d]
        float[] zProj = _w[la + "in_proj_z.weight"];        // [valueDim, d]
        float[] bProj = _w[la + "in_proj_b.weight"];        // [Hv, d]
        float[] aProj = _w[la + "in_proj_a.weight"];        // [Hv, d]
        float[] convW = _w[la + "conv1d.weight"];           // [convDim, 1, K]
        float[] aLog = _w[la + "A_log"], dtBias = _w[la + "dt_bias"], normW = _w[la + "norm.weight"];
        float[] outW = _w[la + "out_proj.weight"];          // [d, valueDim]

        // Projections, then the causal conv over time (left-padded with zeros) and SiLU.
        float[] qkvRaw = new float[T * convDim];
        for (int t = 0; t < T; t++) MatVecRows(qkvProj, convDim, _d, h.AsSpan(t * _d, _d), qkvRaw.AsSpan(t * convDim, convDim));
        float[] qkv = new float[T * convDim];
        for (int t = 0; t < T; t++)
            for (int c = 0; c < convDim; c++)
            {
                float s = 0;
                for (int j = 0; j < K; j++)
                {
                    int src = t - (K - 1) + j;
                    if (src >= 0) s += convW[c * K + j] * qkvRaw[src * convDim + c];
                }
                qkv[t * convDim + c] = s / (1f + MathF.Exp(-s));
            }

        float[] z = new float[T * valueDim], beta = new float[T * Hv], g = new float[T * Hv];
        for (int t = 0; t < T; t++)
        {
            MatVecRows(zProj, valueDim, _d, h.AsSpan(t * _d, _d), z.AsSpan(t * valueDim, valueDim));
            for (int hv = 0; hv < Hv; hv++)
            {
                float b = Dot(bProj.AsSpan(hv * _d, _d), h.AsSpan(t * _d, _d));
                float a = Dot(aProj.AsSpan(hv * _d, _d), h.AsSpan(t * _d, _d)) + dtBias[hv];
                beta[t * Hv + hv] = 1f / (1f + MathF.Exp(-b));
                // g = -exp(A_log) * softplus(a), softplus with torch's threshold of 20.
                float sp = a > 20f ? a : MathF.Log(1f + MathF.Exp(a));
                g[t * Hv + hv] = -MathF.Exp(aLog[hv]) * sp;
            }
        }

        float[] core = new float[T * valueDim];
        float[] state = new float[Hv * dk * dv];
        int ratio = Hv / Hk;
        float[] qn = new float[dk], kn = new float[dk], kvMem = new float[dv], delta = new float[dv];
        for (int t = 0; t < T; t++)
        {
            for (int hv = 0; hv < Hv; hv++)
            {
                int hk = hv / ratio;   // repeat_interleave: value head hv reads key head hv / ratio
                ReadOnlySpan<float> qRow = qkv.AsSpan(t * convDim + hk * dk, dk);
                ReadOnlySpan<float> kRow = qkv.AsSpan(t * convDim + keyDim + hk * dk, dk);
                ReadOnlySpan<float> vRow = qkv.AsSpan(t * convDim + 2 * keyDim + hv * dv, dv);
                L2Normalize(qRow, qn, 1e-6f);
                L2Normalize(kRow, kn, 1e-6f);
                float scale = 1f / MathF.Sqrt(dk);
                for (int c = 0; c < dk; c++) qn[c] *= scale;

                Span<float> S = state.AsSpan(hv * dk * dv, dk * dv);
                float decay = MathF.Exp(g[t * Hv + hv]);
                for (int e = 0; e < S.Length; e++) S[e] *= decay;
                // kv_mem[v] = sum_k S[k, v] * k[k]
                for (int v = 0; v < dv; v++)
                {
                    float s = 0;
                    for (int c = 0; c < dk; c++) s += S[c * dv + v] * kn[c];
                    kvMem[v] = s;
                }
                float beta_t = beta[t * Hv + hv];
                for (int v = 0; v < dv; v++) delta[v] = (vRow[v] - kvMem[v]) * beta_t;
                for (int c = 0; c < dk; c++)
                    for (int v = 0; v < dv; v++) S[c * dv + v] += kn[c] * delta[v];
                // out[v] = sum_k S[k, v] * q[k]
                for (int v = 0; v < dv; v++)
                {
                    float s = 0;
                    for (int c = 0; c < dk; c++) s += S[c * dv + v] * qn[c];
                    core[t * valueDim + hv * dv + v] = s;
                }
            }
        }

        // Gated RMSNorm per value head: weight * norm(core) * sigmoid(z), then the output projection.
        float[] gated = new float[T * valueDim];
        for (int t = 0; t < T; t++)
            for (int hv = 0; hv < Hv; hv++)
            {
                double ss = 0;
                for (int v = 0; v < dv; v++) ss += (double)core[t * valueDim + hv * dv + v] * core[t * valueDim + hv * dv + v];
                float inv = (float)(1.0 / Math.Sqrt(ss / dv + _cfg.RmsNormEps));
                for (int v = 0; v < dv; v++)
                {
                    float zv = z[t * valueDim + hv * dv + v];
                    float gate = _cfg.OutputGateSilu ? zv / (1f + MathF.Exp(-zv)) : 1f / (1f + MathF.Exp(-zv));
                    gated[t * valueDim + hv * dv + v] = normW[v] * (core[t * valueDim + hv * dv + v] * inv) * gate;
                }
            }
        float[] outp = new float[T * _d];
        for (int t = 0; t < T; t++) MatVecRows(outW, _d, valueDim, gated.AsSpan(t * valueDim, valueDim), outp.AsSpan(t * _d, _d));
        return outp;
    }

    /// <summary>Dense causal attention with the query gate and partial M-RoPE (text positions), <c>Qwen4MoeTextAttention.forward</c>.
    /// The sparse indexer selects which keys each query sees (<see cref="Qwen4Indexer.Visibility"/>).</summary>
    private float[] Attention(float[] h, int T, int layer)
    {
        string sa = Prefix + $"layers.{layer}.self_attn.";
        int Hq = _cfg.NumHeads, Hkv = _cfg.NumKvHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim;
        float[] qW = _w[sa + "q_proj.weight"];   // [Hq * 2 * hd, d]
        float[] kW = _w[sa + "k_proj.weight"];   // [Hkv * hd, d]
        float[] vW = _w[sa + "v_proj.weight"];
        float[] oW = _w[sa + "o_proj.weight"];   // [d, Hq * hd]
        float[] qNorm = _w[sa + "q_norm.weight"], kNorm = _w[sa + "k_norm.weight"];

        float[] qFull = new float[T * Hq * 2 * hd];
        float[] k = new float[T * Hkv * hd], v = new float[T * Hkv * hd];
        for (int t = 0; t < T; t++)
        {
            MatVecRows(qW, Hq * 2 * hd, _d, h.AsSpan(t * _d, _d), qFull.AsSpan(t * Hq * 2 * hd, Hq * 2 * hd));
            MatVecRows(kW, Hkv * hd, _d, h.AsSpan(t * _d, _d), k.AsSpan(t * Hkv * hd, Hkv * hd));
            MatVecRows(vW, Hkv * hd, _d, h.AsSpan(t * _d, _d), v.AsSpan(t * Hkv * hd, Hkv * hd));
        }
        // Split each head's 2*hd block into query and gate (torch.chunk on the last dim).
        float[] q = new float[T * Hq * hd], gate = new float[T * Hq * hd];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < Hq; hh++)
            {
                int src = t * Hq * 2 * hd + hh * 2 * hd;
                Array.Copy(qFull, src, q, (t * Hq + hh) * hd, hd);
                Array.Copy(qFull, src + hd, gate, (t * Hq + hh) * hd, hd);
            }
        RmsNormHeads(q, T * Hq, hd, qNorm);
        RmsNormHeads(k, T * Hkv, hd, kNorm);

        // Partial rotary over the first R dims, rotate-half layout, positions 0..T-1.
        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        for (int t = 0; t < T; t++)
        {
            for (int j = 0; j < half; j++)
            {
                float ang = t * invFreq[j];
                float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
                for (int hh = 0; hh < Hq; hh++) RotatePair(q, (t * Hq + hh) * hd, j, half, cs, sn);
                for (int hh = 0; hh < Hkv; hh++) RotatePair(k, (t * Hkv + hh) * hd, j, half, cs, sn);
            }
        }

        // Sparse selection: a query attends only to the keys its indexer selects (plus its causal tail).
        bool[,] visible = Qwen4Indexer.Visibility(_cfg, _w, h, T, Prefix + $"layers.{layer}.self_attn.indexer.");

        float[] ctx = new float[T * Hq * hd];
        int group = Hq / Hkv;
        float scale = 1f / MathF.Sqrt(hd);
        float[] scores = new float[T];
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < Hq; hh++)
            {
                int kvh = hh / group;
                float max = float.NegativeInfinity;
                for (int j = 0; j <= t; j++)
                {
                    if (!visible[t, j]) { scores[j] = float.NegativeInfinity; continue; }
                    float s = 0;
                    for (int c = 0; c < hd; c++) s += q[(t * Hq + hh) * hd + c] * k[(j * Hkv + kvh) * hd + c];
                    scores[j] = s * scale;
                    max = MathF.Max(max, scores[j]);
                }
                float sum = 0;
                for (int j = 0; j <= t; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
                for (int c = 0; c < hd; c++)
                {
                    float acc = 0;
                    for (int j = 0; j <= t; j++) if (visible[t, j]) acc += scores[j] / sum * v[(j * Hkv + kvh) * hd + c];
                    // Output gate: attn * sigmoid(gate).
                    float gv = gate[(t * Hq + hh) * hd + c];
                    ctx[(t * Hq + hh) * hd + c] = acc / (1f + MathF.Exp(-gv));
                }
            }

        float[] outp = new float[T * _d];
        for (int t = 0; t < T; t++) MatVecRows(oW, _d, Hq * hd, ctx.AsSpan(t * Hq * hd, Hq * hd), outp.AsSpan(t * _d, _d));
        return outp;
    }

    /// <summary>Sparse MoE block: router softmax and top-k with renormalized weights, routed SwiGLU experts (fused
    /// <c>gate_up_proj</c> whose first half is the gate), and the shared expert scaled by its sigmoid gate.</summary>
    private float[] Moe(float[] h, int T, int layer)
    {
        string mp = Prefix + $"layers.{layer}.mlp.";
        int E = _cfg.NumExperts, K = _cfg.NumExpertsPerTok, I = _cfg.MoeIntermediateSize, Is = _cfg.SharedExpertIntermediateSize;
        float[] routerW = _w[mp + "gate.weight"];                 // [E, d]
        float[] gateUp = _w[mp + "experts.gate_up_proj"];         // [E, 2I, d]
        float[] down = _w[mp + "experts.down_proj"];              // [E, d, I]
        float[] sGate = _w[mp + "shared_expert.gate_proj.weight"];  // [Is, d]
        float[] sUp = _w[mp + "shared_expert.up_proj.weight"];      // [Is, d]
        float[] sDown = _w[mp + "shared_expert.down_proj.weight"];  // [d, Is]
        float[] sGateW = _w[mp + "shared_expert_gate.weight"];      // [1, d]

        float[] outp = new float[T * _d];
        float[] logits = new float[E], probs = new float[E], act = new float[I], expOut = new float[_d];
        for (int t = 0; t < T; t++)
        {
            ReadOnlySpan<float> x = h.AsSpan(t * _d, _d);
            MatVecRows(routerW, E, _d, x, logits);
            float max = float.NegativeInfinity;
            foreach (float l in logits) max = MathF.Max(max, l);
            float sum = 0;
            for (int e = 0; e < E; e++) { probs[e] = MathF.Exp(logits[e] - max); sum += probs[e]; }
            for (int e = 0; e < E; e++) probs[e] /= sum;
            // top-k by probability, then renormalized (norm_topk_prob)
            int[] order = Enumerable.Range(0, E).OrderByDescending(e => probs[e]).Take(K).ToArray();
            float topSum = 0;
            foreach (int e in order) topSum += probs[e];
            for (int k = 0; k < K; k++)
            {
                int e = order[k];
                float weight = probs[e] / topSum;
                // expert e: down(silu(gate(x)) * up(x)) with gate = first I rows of gate_up
                float[] gu = new float[2 * I];
                MatVecRows(gateUp.AsSpan(e * 2 * I * _d, 2 * I * _d), 2 * I, _d, x, gu);
                for (int j = 0; j < I; j++)
                {
                    float gv = gu[j];
                    act[j] = gv / (1f + MathF.Exp(-gv)) * gu[I + j];
                }
                MatVecRows(down.AsSpan(e * _d * I, _d * I), _d, I, act, expOut);
                for (int c = 0; c < _d; c++) outp[t * _d + c] += weight * expOut[c];
            }

            // shared expert, gated by sigmoid(shared_expert_gate · x)
            float[] sg = new float[Is], su = new float[Is];
            MatVecRows(sGate, Is, _d, x, sg);
            MatVecRows(sUp, Is, _d, x, su);
            for (int j = 0; j < Is; j++) sg[j] = sg[j] / (1f + MathF.Exp(-sg[j])) * su[j];
            float[] sOut = new float[_d];
            MatVecRows(sDown, _d, Is, sg, sOut);
            float gateScalar = 1f / (1f + MathF.Exp(-Dot(sGateW, x)));
            for (int c = 0; c < _d; c++) outp[t * _d + c] += gateScalar * sOut[c];
        }
        return outp;
    }

    // --- helpers -----------------------------------------------------------------------------------------------------

    private void RmsNormHeads(float[] x, int rows, int hd, float[] weight) => Qwen4Host.RmsNormHeads(x, rows, hd, weight, _cfg.RmsNormEps);

    private static bool IsUsed(string key, Qwen4Config cfg)
    {
        if (!key.StartsWith(Prefix, StringComparison.Ordinal) && !key.StartsWith("lm_head", StringComparison.Ordinal)) return false;
        return true;
    }

    /// <summary>The tensor keys a checkpoint needs in its shipped layout for this config: the loader's keys, the routed experts
    /// in their fused form, and the n-gram buffers and first table shard of each PLE layer. Used to check a real index without
    /// loading tensors. The loader also accepts per-expert experts, which this list does not name.</summary>
    public static IEnumerable<string> RequiredTensorKeys(Qwen4Config cfg)
    {
        foreach (string k in RequiredKeys(cfg)) yield return k;
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            yield return p + "mlp.experts.gate_up_proj";
            yield return p + "mlp.experts.down_proj";
        }
        foreach (int layer in cfg.PleLayers)
        {
            string ek = Prefix + $"layers.{layer}.ple.ple_embedding.";
            yield return ek + "layer_multipliers";
            yield return ek + "ngram_heads_vocab_sizes";
            yield return ek + "ngram_heads_offsets";
            yield return ek + "ngram_embedding.shard_0.weight";
        }
    }

    /// <summary>How the keys of a checkpoint index divide for this config. <see cref="Needed"/>: read by the trunk, or a quantized companion
    /// of one (<c>_scale_inv</c>, <c>_scale</c>, <c>_scale_2</c>), or a per-expert routed tensor. <see cref="Skipped"/>: known and not built, with
    /// the reason. <see cref="Unclassified"/>: neither, so the reader does not know the tensor.</summary>
    internal sealed record KeyClassification(IReadOnlyList<string> Needed, IReadOnlyList<(string Key, string Reason)> Skipped, IReadOnlyList<string> Unclassified);

    private static readonly System.Text.RegularExpressions.Regex PerExpertKey = new(
        @"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight(_scale_inv|_scale|_scale_2)?$",
        System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    /// <summary>Classifies the keys of a checkpoint index for <paramref name="cfg"/>. The vision tower, the MTP drafter (<c>mtp.*</c>) and the
    /// further n-gram shards of a PLE table are skipped by name; anything else the trunk does not read is unclassified.</summary>
    internal static KeyClassification ClassifyKeys(Qwen4Config cfg, IEnumerable<string> present)
    {
        HashSet<string> required = RequiredTensorKeys(cfg).ToHashSet(StringComparer.Ordinal);
        string[] tablePrefixes = cfg.PleLayers.Select(l => Prefix + $"layers.{l}.ple.ple_embedding.ngram_embedding.shard_").ToArray();
        List<string> needed = [], unclassified = [];
        List<(string Key, string Reason)> skipped = [];
        foreach (string k in present.OrderBy(k => k, StringComparer.Ordinal))
        {
            if (required.Contains(k) || IsCompanionOf(k, required) || PerExpertKey.IsMatch(k))
            {
                needed.Add(k);
            }
            else if (k.StartsWith("model.visual.", StringComparison.Ordinal))
            {
                skipped.Add((k, "vision tower: not built in the Qwen4 reference"));
            }
            else if (k.StartsWith("mtp.", StringComparison.Ordinal))
            {
                skipped.Add((k, "MTP drafter: skipped by name (speculative decoding is not built)"));
            }
            else if (tablePrefixes.Any(p => k.StartsWith(p, StringComparison.Ordinal)))
            {
                skipped.Add((k, "further n-gram table shard: read by row through the layer's table"));
            }
            else
            {
                unclassified.Add(k);
            }
        }
        return new KeyClassification(needed, skipped, unclassified);
    }

    private static bool IsCompanionOf(string key, HashSet<string> required)
    {
        foreach (string suffix in new[] { Qwen4QuantizedWeights.Fp8ScaleSuffix, Qwen4QuantizedWeights.Nvfp4ScaleSuffix, Qwen4QuantizedWeights.Nvfp4GlobalSuffix })
        {
            if (key.EndsWith(suffix, StringComparison.Ordinal) && required.Contains(key[..^suffix.Length])) return true;
        }
        return false;
    }

    private static IEnumerable<string> RequiredKeys(Qwen4Config cfg)
    {
        yield return Prefix + "embed_tokens.weight";
        yield return "lm_head.weight";
        yield return Prefix + "hyper_connection_mixer.hc_norm.weight";
        yield return Prefix + "hyper_connection_mixer.input_mix_weight_down.weight";
        yield return Prefix + "hyper_connection_mixer.input_mix_weight_up.weight";
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            foreach (string hc in new[] { "attn_hyper_connection.", "mlp_hyper_connection." })
            {
                yield return p + hc + "hc_norm.weight";
                yield return p + hc + "input_mix_weight_down.weight";
                yield return p + hc + "input_mix_weight_up.weight";
                yield return p + hc + "block_inject_weight.weight";
            }
            if (cfg.IsLinear(i))
            {
                foreach (string k in new[] { "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight" })
                    yield return p + "linear_attn." + k;
            }
            else
            {
                foreach (string k in new[] { "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight" })
                    yield return p + "self_attn." + k;
                foreach (string k in new[] { "index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight" })
                    yield return p + "self_attn.indexer." + k;
            }
            if (Array.IndexOf(cfg.PleLayers, i) >= 0)
            {
                foreach (string k in new[] { "key_proj.weight", "value_proj.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight" })
                    yield return p + "ple." + k;
            }
            yield return p + "mlp.gate.weight";
            yield return p + "mlp.shared_expert.gate_proj.weight";
            yield return p + "mlp.shared_expert.up_proj.weight";
            yield return p + "mlp.shared_expert.down_proj.weight";
            yield return p + "mlp.shared_expert_gate.weight";
        }
    }

    /// <summary>Makes the routed experts available as the fused stacks the forward reads: <c>gate_up_proj [E, 2I, d]</c>
    /// (gate rows first) and <c>down_proj [E, d, I]</c>. A checkpoint that ships them fused is used as is; one that ships
    /// per-expert <c>gate_proj</c>, <c>up_proj</c> and <c>down_proj</c> tensors is fused here, the same way.</summary>
    private static void FuseExperts(Dictionary<string, float[]> w, Qwen4Config cfg, int layer)
    {
        string mp = Prefix + $"layers.{layer}.mlp.experts.";
        int E = cfg.NumExperts, I = cfg.MoeIntermediateSize, d = cfg.HiddenSize;
        if (w.ContainsKey(mp + "gate_up_proj") && w.ContainsKey(mp + "down_proj")) return;

        float[] gateUp = new float[E * 2 * I * d], down = new float[E * d * I];
        for (int e = 0; e < E; e++)
        {
            string ek = mp + e + ".";
            if (!w.TryGetValue(ek + "gate_proj.weight", out float[]? gate) || !w.TryGetValue(ek + "up_proj.weight", out float[]? up)
                || !w.TryGetValue(ek + "down_proj.weight", out float[]? dn))
                throw new InvalidDataException($"Layer {layer} has neither the fused experts nor per-expert tensors for expert {e}.");
            Array.Copy(gate, 0, gateUp, e * 2 * I * d, I * d);
            Array.Copy(up, 0, gateUp, e * 2 * I * d + I * d, I * d);
            Array.Copy(dn, 0, down, e * d * I, d * I);
        }
        w[mp + "gate_up_proj"] = gateUp;
        w[mp + "down_proj"] = down;
    }

    private static Dictionary<string, string> ReadWeightMap(string dir)
    {
        string indexPath = Path.Combine(dir, "model.safetensors.index.json");
        Dictionary<string, string> map = new(StringComparer.Ordinal);
        if (File.Exists(indexPath))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(indexPath));
            foreach (JsonProperty kv in doc.RootElement.GetProperty("weight_map").EnumerateObject())
                map[kv.Name] = kv.Value.GetString() ?? throw new InvalidDataException("Bad weight map entry.");
            return map;
        }
        foreach (string file in Directory.GetFiles(dir, "*.safetensors"))
        {
            using SafeTensorFile f = SafeTensorFile.Open(file);
            foreach (string key in f.Keys) map[key] = Path.GetFileName(file);
        }
        return map;
    }
}
