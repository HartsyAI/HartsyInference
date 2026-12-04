using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Qwen4-35B-A3B text trunk on the engine's <see cref="IBackend"/> (CPU for now). It runs the same forward as
/// <see cref="Qwen4ReferenceModel"/>: the gated residual read and the write go through the shared <see cref="GatedResidualHost"/>
/// and <see cref="IBackend.HcPostMix"/>, attention through <see cref="IBackend.ScaledDotProductAttention"/> with the sparse
/// indexer's selection as an additive mask, the Gated DeltaNet through the shared conv and delta ops, and the norms and
/// activations through the backend. Projections and the router's top-k are host F32 (<see cref="HostMath.Linear"/>).
/// </summary>
public sealed partial class Qwen4Model : IDisposable
{
    private const string Prefix = "model.language_model.";

    private readonly IBackend _backend;
    private readonly Qwen4Config _cfg;

    /// <summary>The parsed checkpoint config.</summary>
    public Qwen4Config Config => _cfg;
    private readonly Dictionary<string, float[]> _w;
    private readonly Dictionary<int, Qwen4PleLayer> _ple;
    private readonly List<IDisposable> _owned;
    private readonly Dictionary<string, Tensor> _tensors = new(StringComparer.Ordinal);
    private readonly int _d, _n, _D, _r, _V;
    private bool _disposed;

    private Qwen4Model(IBackend backend, Qwen4Weights loaded)
    {
        _backend = backend;
        _cfg = loaded.Config;
        _w = loaded.Weights;
        _ple = loaded.Ple;
        _owned = loaded.Owned;
        _d = _cfg.HiddenSize;
        _n = _cfg.HcCount;
        _D = _n * _d;
        _r = _cfg.HcLowRank;
        _V = _cfg.VocabSize;
    }

    /// <summary>Loads a Qwen4 checkpoint directory onto <paramref name="backend"/>.</summary>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (only the CPU and CUDA backends do; Vulkan is not built).</exception>
    /// <param name="adjust">Optional change to the parsed config, for negative controls that flip one formula; production callers pass null.</param>
    public static Qwen4Model Load(string dir, IBackend backend, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireQwen4Backend(backend);
        return FromWeights(backend, Qwen4ReferenceModel.LoadWeights(dir, adjust));
    }

    /// <summary>Refuses a backend with no Qwen4 path by name. The CPU and CUDA backends have one; any other backend is refused before it runs an op.</summary>
    internal static void RequireQwen4Backend(IBackend backend)
    {
        if (backend is CpuBackend || backend.Device.IsCuda) return;
        throw new NotSupportedException($"Qwen4Model runs on the CPU and CUDA backends only; {backend.GetType().Name} has no Qwen4 path yet.");
    }

    /// <summary>Builds the trunk from already-read weights (the safetensors reader or <see cref="Qwen4GgufWeights"/>), taking ownership of them.</summary>
    internal static Qwen4Model FromWeights(IBackend backend, Qwen4Weights loaded)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireQwen4Backend(backend);
        Qwen4Model model = new(backend, loaded);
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

    /// <summary>The final hidden rows after the output mixer, <c>[seq, hidden]</c> row-major, before <c>lm_head</c>. Full recompute over <paramref name="ids"/>.</summary>
    public float[] Hidden(int[] ids) => Hidden(ids, null);

    /// <summary><c>lm_head</c> over <paramref name="rows"/> hidden rows, <c>[rows, vocab]</c> row-major.</summary>
    public float[] Project(float[] hidden, int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Lin(hidden, rows, _d, _V, "lm_head.weight");
    }

    /// <summary>A projection <c>y = x Wᵀ</c> on the backend: <paramref name="x"/> is <c>[rows, inDim]</c> host F32, the result
    /// <c>[rows, outDim]</c>. The weight is the <paramref name="outDim"/> × <paramref name="inDim"/> slice of <c>_w[key]</c> at
    /// <paramref name="offset"/>, kept as a backend tensor for the life of the model.</summary>
    private float[] Lin(ReadOnlySpan<float> x, int rows, int inDim, int outDim, string key, int offset = 0)
    {
        using Tensor xT = HostMath.Tensor(x, rows, inDim);
        using Tensor yT = new(new TensorShape(rows, outDim), DType.F32);
        _backend.Linear(yT, xT, WeightTensor(key, offset, outDim, inDim), null);
        return yT.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>The backend tensor of <c>_w[key]</c> from <paramref name="offset"/> (<paramref name="outDim"/> × <paramref name="inDim"/> values), built once.</summary>
    private Tensor WeightTensor(string key, int offset, int outDim, int inDim)
    {
        string cacheKey = $"{key}@{offset}";
        if (_tensors.TryGetValue(cacheKey, out Tensor? t)) return t;
        t = HostMath.Tensor(_w[key].AsSpan(offset, outDim * inDim), outDim, inDim);
        _tensors[cacheKey] = t;
        return t;
    }

    private float[] Hidden(int[] ids, List<float[]>? streams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        int T = ids.Length;
        float[] x = Embed(ids, T);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_ple.TryGetValue(i, out Qwen4PleLayer? ple))
            {
                float[] delta = ple.Forward(x, ids);
                for (int e = 0; e < x.Length; e++) x[e] += delta[e];
            }
            string p = Prefix + $"layers.{i}.";

            // Attention (or Gated DeltaNet) behind the attention gated residual.
            float[] attnIn = new float[T * _d], attnInject = new float[T * _n];
            ReadGatedResidual(x, T, p + "attn_hyper_connection.", attnIn, attnInject);
            float[] sub = _cfg.IsLinear(i) ? DeltaNetLayer(attnIn, T, i) : AttentionLayer(attnIn, T, i);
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

    private float[] Embed(int[] ids, int T)
    {
        float[] embed = _w[Prefix + "embed_tokens.weight"];
        float[] x = new float[T * _D];
        for (int t = 0; t < T; t++)
        {
            int id = ids[t];
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
            for (int g = 0; g < _n; g++) Array.Copy(embed, id * _d, x, t * _D + g * _d, _d);
        }
        return x;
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
