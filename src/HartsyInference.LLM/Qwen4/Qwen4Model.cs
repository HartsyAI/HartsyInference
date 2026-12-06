using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using HartsyInference.ModelAssets.Gguf.Codecs;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Qwen4-35B-A3B text trunk on the engine's <see cref="IBackend"/>. Every projection and expert multiply runs through
/// <see cref="IBackend.Linear"/> on the weight as the checkpoint holds it: F32, or a quantized GGUF block format kept packed (CUDA only).
/// The gated residual read is host code over the host floats; its write, attention, the Gated DeltaNet conv and delta scan, and the norms
/// and activations go through the backend. The router's softmax and top-k are host code.
/// </summary>
public sealed partial class Qwen4Model : IDisposable
{
    private const string Prefix = "model.language_model.";

    private readonly IBackend _backend;
    private readonly Qwen4Config _cfg;

    /// <summary>The parsed checkpoint config.</summary>
    public Qwen4Config Config => _cfg;

    /// <summary>Host F32 values: norms, gated-residual parameters, the indexer, the PLE projections and the small GDN parameters.</summary>
    private readonly Dictionary<string, float[]> _w;

    /// <summary>The backend matrices, by trunk key (F32, or packed quantized on CUDA).</summary>
    private readonly Dictionary<string, Tensor> _m;

    /// <summary>For a GGUF checkpoint: grouped value head <c>g</c> is tiled index <c>_valueOrder[g]</c>. Null when the value heads are grouped.</summary>
    private readonly int[]? _valueOrder;

    private readonly Dictionary<int, Qwen4PleLayer> _ple;
    private readonly List<IDisposable> _owned;
    private readonly Dictionary<string, Tensor> _tensors = new(StringComparer.Ordinal);
    private readonly int _d, _n, _D, _r, _V;
    private readonly Qwen4ExpertResidency _experts;
    private bool _disposed;

    private Qwen4Model(IBackend backend, Qwen4Weights loaded, long expertBudgetBytes)
    {
        _backend = backend;
        _cfg = loaded.Config;
        _w = loaded.Weights;
        _m = loaded.Matrices;
        _valueOrder = loaded.ValueHeadOrder;
        _ple = loaded.Ple;
        _owned = loaded.Owned;
        _d = _cfg.HiddenSize;
        _n = _cfg.HcCount;
        _D = _n * _d;
        _r = _cfg.HcLowRank;
        _V = _cfg.VocabSize;
        _experts = new Qwen4ExpertResidency(backend, expertBudgetBytes);
    }

    /// <summary>Routed-expert residency counters: lookups that found the expert resident, lookups that uploaded it, and releases.</summary>
    internal Qwen4ExpertResidency.Counters ExpertCounters => _experts.Stats;

    /// <summary>Loads a Qwen4 checkpoint directory onto <paramref name="backend"/>.</summary>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (only the CPU and CUDA backends do; Vulkan is not built).</exception>
    /// <param name="adjust">Optional change to the parsed config, for negative controls that flip one formula; production callers pass null.</param>
    /// <param name="expertBudgetBytes">Device bytes the routed experts may keep resident between uses; null takes <see cref="DefaultExpertBudget"/>.</param>
    public static Qwen4Model Load(string dir, IBackend backend, Func<Qwen4Config, Qwen4Config>? adjust = null, long? expertBudgetBytes = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireQwen4Backend(backend);
        return FromWeights(backend, Qwen4ReferenceModel.LoadWeights(dir, adjust), expertBudgetBytes);
    }

    /// <summary>The expert budget when none is given: half the device's free memory at load on a CUDA backend, and none on the CPU, where
    /// an expert's weights are read in place and nothing is uploaded to release.</summary>
    internal static long DefaultExpertBudget(IBackend backend)
    {
        if (!backend.Device.IsCuda) return 0;
        (long FreeBytes, long TotalBytes) info = backend.GetVramInfo();
        return info.FreeBytes / 2;
    }

    /// <summary>Refuses a backend with no Qwen4 path by name. The CPU and CUDA backends have one; any other backend is refused before it runs an op.</summary>
    internal static void RequireQwen4Backend(IBackend backend)
    {
        if (backend is CpuBackend || backend.Device.IsCuda) return;
        throw new NotSupportedException($"Qwen4Model runs on the CPU and CUDA backends only; {backend.GetType().Name} has no Qwen4 path yet.");
    }

    /// <summary>Builds the trunk from already-read weights (the safetensors reader or <see cref="Qwen4GgufWeights"/>), taking ownership of them.</summary>
    /// <exception cref="NotSupportedException">The CPU backend was asked to multiply a quantized matrix: only the CUDA backend keeps quantized weights packed.</exception>
    internal static Qwen4Model FromWeights(IBackend backend, Qwen4Weights loaded, long? expertBudgetBytes = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireQwen4Backend(backend);
        if (backend is CpuBackend)
        {
            foreach (KeyValuePair<string, Tensor> kv in loaded.Matrices)
            {
                if (kv.Value.DType.IsQuantized)
                    throw new NotSupportedException($"Qwen4Model on the CPU backend reads F32 matrices; '{kv.Key}' is {kv.Value.DType}, a packed quantized weight, which only the CUDA backend multiplies.");
            }
        }
        Qwen4Model model = new(backend, loaded, expertBudgetBytes ?? DefaultExpertBudget(backend));
        try
        {
            model.BuildBackendParameters();
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Runs the trunk over <paramref name="ids"/> and returns the logits, <c>[seq, vocab]</c> row-major.</summary>
    public float[] Logits(int[] ids) => Run(ids, null);

    /// <summary>Runs the trunk and returns the residual stream after each decoder layer, <c>[seq, hc * hidden]</c> each.</summary>
    public float[][] Streams(int[] ids)
    {
        List<float[]> streams = [];
        Run(ids, streams);
        return [.. streams];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _experts.Clear();
        foreach (Tensor t in _tensors.Values) t.Dispose();
        _tensors.Clear();
        foreach (IDisposable d in _owned) d.Dispose();
        _owned.Clear();
    }

    /// <summary>Parameters the backend reads as tensors. The Qwen4 norms apply <c>1 + w</c>, folded here once so
    /// <see cref="IBackend.RmsNorm"/> computes the same product; the DeltaNet decay is <c>-exp(A_log)</c>.</summary>
    private void BuildBackendParameters()
    {
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            if (_cfg.IsLinear(i))
            {
                string la = p + "linear_attn.";
                _tensors[la + "conv1d.weight"] = HostMath.Tensor(_w[la + "conv1d.weight"], ConvDim(), _cfg.LinearConvKernel);
                _tensors[la + "dt_bias"] = HostMath.Tensor(_w[la + "dt_bias"], _cfg.LinearNumValueHeads);
                float[] decay = new float[_cfg.LinearNumValueHeads];
                float[] aLog = _w[la + "A_log"];
                for (int h = 0; h < decay.Length; h++) decay[h] = -MathF.Exp(aLog[h]);
                _tensors[la + "neg_exp_A"] = HostMath.Tensor(decay, decay.Length);
                _tensors[la + "norm.weight"] = HostMath.Tensor(_w[la + "norm.weight"], _cfg.LinearValueHeadDim);
            }
            else
            {
                string sa = p + "self_attn.";
                _tensors[sa + "q_norm.weight"] = Folded(_w[sa + "q_norm.weight"], _cfg.HeadDim);
                _tensors[sa + "k_norm.weight"] = Folded(_w[sa + "k_norm.weight"], _cfg.HeadDim);
            }
        }
    }

    private int ConvDim() => 2 * _cfg.LinearNumKeyHeads * _cfg.LinearKeyHeadDim + _cfg.LinearNumValueHeads * _cfg.LinearValueHeadDim;

    private static Tensor Folded(float[] w, int dim)
    {
        float[] one = new float[dim];
        for (int c = 0; c < dim; c++) one[c] = 1f + w[c];
        return HostMath.Tensor(one, dim);
    }

    private float[] Run(int[] ids, List<float[]>? streams) => Project(Hidden(ids, streams), ids.Length);

    /// <summary>The final hidden rows after the output mixer, <c>[seq, hidden]</c> row-major, before <c>lm_head</c>. Full recompute over
    /// <paramref name="ids"/>: a fresh state, so every row is computed from the whole sequence.</summary>
    public float[] Hidden(int[] ids) => Hidden(ids, null);

    /// <summary>Bytes the carried state of a <paramref name="tokens"/>-long sequence holds: per token, the attention keys and values, the
    /// indexer's raw and pooled keys and the PLE gated values; and for each Gated DeltaNet layer its fixed conv history and recurrent state.</summary>
    internal long EstimateStateBytes(int tokens)
    {
        long perToken = 4;   // the id
        long fixedBytes = 0;
        int kvWidth = _cfg.NumKvHeads * _cfg.HeadDim, Di = _cfg.IndexerHeadDim, G = Math.Max(1, _cfg.IndexerCompressRatio);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_cfg.IsLinear(i))
                fixedBytes += ((long)(_cfg.LinearConvKernel - 1) * ConvDim() + (long)_cfg.LinearNumValueHeads * _cfg.LinearValueHeadDim * _cfg.LinearKeyHeadDim) * sizeof(float);
            else
                perToken += (2L * kvWidth + Di + Di / G) * sizeof(float);
            if (_ple.ContainsKey(i)) perToken += (long)_D * sizeof(float);
        }
        return fixedBytes + tokens * perToken;
    }

    /// <summary>A sequence's carried state, empty: nothing processed, every layer's history at its initial value.</summary>
    internal Qwen4DecodeState NewState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Qwen4DecodeState st = new(_cfg.NumLayers);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            Qwen4LayerState ls = st.Layers[i];
            if (_cfg.IsLinear(i))
            {
                ls.ConvHistory = HostMath.Tensor(new float[(_cfg.LinearConvKernel - 1) * ConvDim()], _cfg.LinearConvKernel - 1, ConvDim());
                ls.Recurrent = HostMath.Tensor(new float[_cfg.LinearNumValueHeads * _cfg.LinearValueHeadDim * _cfg.LinearKeyHeadDim],
                    _cfg.LinearNumValueHeads, _cfg.LinearValueHeadDim, _cfg.LinearKeyHeadDim);
            }
            else
            {
                int kvWidth = _cfg.NumKvHeads * _cfg.HeadDim;
                ls.Keys = new Qwen4Rows(kvWidth);
                ls.Values = new Qwen4Rows(kvWidth);
                ls.Indexer = new Qwen4IndexerCache(_cfg, _w, Prefix + $"layers.{i}.self_attn.indexer.");
            }
            if (_ple.ContainsKey(i)) ls.PleGated = new Qwen4Rows(_D);
        }
        return st;
    }

    /// <summary>Runs the new <paramref name="ids"/> on top of the sequence <paramref name="st"/> holds and returns their final hidden rows,
    /// <c>[new, hidden]</c>. Each layer reads its carried past, so a decode step costs its own rows, not the sequence. The first call on
    /// an empty state is the prefill; the result is the same as <see cref="Hidden(int[])"/> over the whole sequence.</summary>
    /// <param name="streams">When given, the residual stream after each layer for the new rows, appended in layer order.</param>
    internal float[] Advance(Qwen4DecodeState st, int[] ids, List<float[]>? streams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(st);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        foreach (int id in ids)
        {
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
        }
        int T = ids.Length, start = st.Length;
        st.Ids.AddRange(ids);
        int[] all = st.Ids.ToArray();
        float[] x = Embed(ids, T);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_ple.TryGetValue(i, out Qwen4PleLayer? ple))
            {
                float[] delta = ple.Forward(x, all, start, st.Layers[i].PleGated!);
                for (int e = 0; e < x.Length; e++) x[e] += delta[e];
            }
            string p = Prefix + $"layers.{i}.";

            // Attention (or Gated DeltaNet) behind the attention gated residual.
            float[] attnIn = new float[T * _d], attnInject = new float[T * _n];
            ReadGatedResidual(x, T, p + "attn_hyper_connection.", attnIn, attnInject);
            float[] sub = _cfg.IsLinear(i) ? DeltaNetLayer(attnIn, T, i, st) : AttentionLayer(attnIn, T, i, st);
            x = Mix(x, attnInject, sub, T);

            // MoE behind the MLP gated residual.
            float[] mlpIn = new float[T * _d], mlpInject = new float[T * _n];
            ReadGatedResidual(x, T, p + "mlp_hyper_connection.", mlpIn, mlpInject);
            float[] ffn = MoeLayer(mlpIn, T, i);
            x = Mix(x, mlpInject, ffn, T);

            streams?.Add((float[])x.Clone());
        }

        float[] final = new float[T * _d];
        ReadGatedResidual(x, T, Prefix + "hyper_connection_mixer.", final, null);
        return final;
    }

    /// <summary><c>lm_head</c> over <paramref name="rows"/> hidden rows, <c>[rows, vocab]</c> row-major.</summary>
    public float[] Project(float[] hidden, int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Lin(hidden, rows, _d, _V, "lm_head.weight");
    }

    /// <summary>A projection <c>y = x Wᵀ</c> on the backend: <paramref name="x"/> is <c>[rows, inDim]</c> host F32, the result
    /// <c>[rows, outDim]</c>. The weight is the matrix <paramref name="key"/> of the checkpoint, as held (packed or F32).</summary>
    private float[] Lin(ReadOnlySpan<float> x, int rows, int inDim, int outDim, string key)
    {
        Tensor weight = _m[key];
        using Tensor xT = HostMath.Tensor(x, rows, inDim);
        using Tensor yT = new(new TensorShape(rows, outDim), DType.F32);
        _backend.Linear(yT, xT, weight, null);
        return yT.AsReadOnlySpan<float>().ToArray();
    }

    private float[] Hidden(int[] ids, List<float[]>? streams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        using Qwen4DecodeState fresh = NewState();
        return Advance(fresh, ids, streams);
    }

    /// <summary>The residual stream of every token: the embedding row, replicated into each of the <c>n</c> groups. A quantized table is
    /// decoded one row at a time by its codec (rows are whole blocks), so the table is never widened.</summary>
    private float[] Embed(int[] ids, int T)
    {
        Tensor table = _m[Prefix + "embed_tokens.weight"];
        float[] x = new float[T * _D];
        float[] row = new float[_d];
        for (int t = 0; t < T; t++)
        {
            int id = ids[t];
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
            EmbedRow(table, id, row);
            for (int g = 0; g < _n; g++) Array.Copy(row, 0, x, t * _D + g * _d, _d);
        }
        return x;
    }

    /// <summary>Row <paramref name="id"/> of the embedding table as F32: a copy of an F32 row, or the codec's decode of its block bytes.</summary>
    private static unsafe void EmbedRow(Tensor table, int id, float[] dst)
    {
        if (table.DType == DType.F32)
        {
            table.AsReadOnlySpan<float>().Slice(id * dst.Length, dst.Length).CopyTo(dst);
            return;
        }
        if (!table.DType.IsQuantized || !GgufCodecRegistry.Supports(table.DType))
            throw new NotSupportedException($"The Qwen4 embedding table is {table.DType}; the trunk has no row decode for it.");
        long rowBytes = (long)dst.Length / table.DType.BlockElementCount * table.DType.BlockByteSize;
        fixed (float* p = dst) GgufCodecRegistry.Get(table.DType).DequantizeToF32((byte*)table.DataPointer + id * rowBytes, p, dst.Length);
    }

    /// <summary>The gated residual read side for every row: the sublayer input and, with <paramref name="inject"/>, the write weights.</summary>
    private void ReadGatedResidual(float[] x, int T, string hc, float[] mixed, float[]? inject)
    {
        float[] hcNorm = _w[hc + "hc_norm.weight"], down = _w[hc + "input_mix_weight_down.weight"], up = _w[hc + "input_mix_weight_up.weight"];
        float[] injectWeight = inject is null ? [] : _w[hc + "block_inject_weight.weight"];
        float[] scratch = new float[GatedResidualHost.ScratchLength(_n, _d, _r)];
        for (int t = 0; t < T; t++)
        {
            GatedResidualHost.Read(x.AsSpan(t * _D, _D), _n, _d, _r, _cfg.RmsNormEps, hcNorm, down, up, injectWeight,
                mixed.AsSpan(t * _d, _d), inject is null ? Span<float>.Empty : inject.AsSpan(t * _n, _n), scratch);
        }
    }

    /// <summary>The gated residual's write side, <c>out[g] = x[g] + inject[g] * sub</c>, as the backend's HcPostMix with an identity comb.</summary>
    private float[] Mix(float[] residual, float[] inject, float[] sub, int T)
    {
        float[] identity = new float[T * _n * _n];
        for (int t = 0; t < T; t++)
            for (int g = 0; g < _n; g++) identity[(t * _n + g) * _n + g] = 1f;
        using Tensor resT = HostMath.Tensor(residual, T, _n, _d);
        using Tensor subT = HostMath.Tensor(sub, T, _d);
        using Tensor postT = HostMath.Tensor(inject, T, _n);
        using Tensor combT = HostMath.Tensor(identity, T, _n, _n);
        using Tensor outT = new(new TensorShape(T, _n, _d), DType.F32);
        _backend.HcPostMix(outT, subT, resT, postT, combT);
        return outT.AsReadOnlySpan<float>().ToArray();
    }
}
