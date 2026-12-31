using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Inkling2.Inkling2Ops;

namespace HartsyInference.LLM.Inkling2;

/// <summary>A physical layer. Repeated visits share projections and controllers, never sequence state.</summary>
internal sealed class Inkling2Layer : IDisposable
{
    private readonly Inkling2Config _cfg;
    private readonly bool _local;
    private readonly Inkling2Attention _attention;
    private readonly Inkling2Moe _moe;
    private readonly Tensor? _attnQuery, _message;
    private readonly Tensor _qNorm, _kNorm, _vNorm, _ffnQuery, _ffnNorm, _ffnConv;
    private readonly Controller[] _controls = [];

    internal Inkling2Layer(int layer, Inkling2Config config, IReadOnlyDictionary<string, Tensor> weights)
    {
        _cfg = config;
        _attention = new Inkling2Attention(layer, config, weights);
        int h = config.HiddenSize;
        Tensor Get(string key, int rows, int width = 0) => Weight(weights, $"blk.{layer}.{key}.weight", rows, width);
        _local = config.Sliding[layer];
        if (_local)
        {
            _qNorm = _kNorm = _vNorm = Get("attn_norm", h);
            if (layer != 0) _attnQuery = Get("attn_res_query", h);
        }
        else
        {
            _qNorm = Get("attn_q_inp_norm", h);
            _kNorm = Get("attn_k_inp_norm", h);
            _vNorm = Get("attn_v_inp_norm", h);
            if (layer != 0) _attnQuery = Get("attn_res_query", 3, h);
        }
        _ffnQuery = Get("ffn_res_query", h);
        _ffnNorm = Get("ffn_norm", h);
        _ffnConv = Get("ffn_post_conv", h, config.ConvSize);
        if (layer >= config.CoreStart && layer < config.CoreEnd)
        {
            _message = Get("loop_msg_query", 4, h);
            _controls = new Controller[4];
            int i = 0;
            foreach (string name in new[] { "q", "k", "v", "ffn" })
            {
                string prefix = $"loop_{name}_ctrl_";
                _controls[i++] = new Controller(Get(prefix + "down", config.GateRank, 2 * h),
                    Get(prefix + "gain", h, config.GateRank), Get(prefix + "forget", h, config.GateRank));
            }
        }
        _moe = new Inkling2Moe(layer, config, weights);
    }

    internal void Forward(IBackend backend, Inkling2Sequence.Visit state, int start, Tensor input, Tensor output,
        Span<Tensor> blocks, int blockCount, bool boundary, ReadOnlySpan<Tensor> bank, CancellationToken cancel)
    {
        using Tensor current = Normalize(input);
        using Tensor q = new(input.Shape, DType.F32);
        // Local attention has one residual query and norm. Later passes add a distinct controller to each input.
        bool shared = _local && bank.IsEmpty;
        using Tensor? k = shared ? null : new(input.Shape, DType.F32);
        using Tensor? v = shared ? null : new(input.Shape, DType.F32);
        Prepare(backend, q, _qNorm, _attnQuery, 0, 0, blocks[..blockCount], current, input, bank);
        if (k is not null && v is not null)
        {
            Prepare(backend, k, _kNorm, _attnQuery, _local ? 0 : 1, 1, blocks[..blockCount], current, input, bank);
            Prepare(backend, v, _vNorm, _attnQuery, _local ? 0 : 2, 2, blocks[..blockCount], current, input, bank);
        }
        _attention.Forward(backend, state, start, q, k ?? q, v ?? q, output, cancel);
        if (boundary)
        {
            current.AsReadOnlySpan<float>().CopyTo(blocks[blockCount++].AsSpan<float>());
        }
        else ElementWiseKernels.Add(output, output, input);
        using Tensor normalized = Normalize(output);
        using Tensor ffn = new(input.Shape, DType.F32);
        Prepare(backend, ffn, _ffnNorm, _ffnQuery, 0, 3, blocks[..blockCount], normalized, output, bank);
        using Tensor expert = _moe.Forward(backend, ffn);
        state.Convolve(expert, _ffnConv, null, start, 2 * _cfg.KvWidth + _cfg.HiddenSize, _cfg.HiddenSize);
        ElementWiseKernels.Add(output, output, expert);
    }

    private void Prepare(IBackend backend, Tensor target, Tensor norm, Tensor? query, int index, int controller,
        ReadOnlySpan<Tensor> blocks, Tensor normalized, Tensor input, ReadOnlySpan<Tensor> bank)
    {
        if (query is null) input.AsReadOnlySpan<float>().CopyTo(target.AsSpan<float>());
        else Mix(target, blocks, normalized, query, index);
        if (!bank.IsEmpty)
        {
            using Tensor message = new(input.Shape, DType.F32);
            Mix(message, bank[..^1], bank[^1], _message!, controller);
            _controls[controller].Apply(backend, target, message);
        }
        HostMath.RmsNormRows(target.AsSpan<float>(), norm.AsReadOnlySpan<float>(), _cfg.HiddenSize, _cfg.Epsilon);
    }

    public void Dispose() => _moe.Dispose();

    private readonly record struct Controller(Tensor Down, Tensor Gain, Tensor Forget)
    {
        internal void Apply(IBackend backend, Tensor current, Tensor message)
        {
            int rows = (int)current.Shape[0], h = (int)current.Shape[1];
            using Tensor concat = new(new TensorShape(rows, h * 2), DType.F32);
            Span<float> x = current.AsSpan<float>(), both = concat.AsSpan<float>();
            ReadOnlySpan<float> m = message.AsReadOnlySpan<float>();
            for (int off = 0; off < x.Length; off += h)
            {
                Normalize(x.Slice(off, h), both.Slice(off * 2, h));
                Normalize(m.Slice(off, h), both.Slice(off * 2 + h, h));
            }
            using Tensor gate = Linear(backend, concat, Down);
            using Tensor gain = Linear(backend, gate, Gain);
            using Tensor forget = Linear(backend, gate, Forget);
            ApplyController(current, message, gain, forget);
        }
    }
}
