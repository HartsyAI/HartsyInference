using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Inkling2.Inkling2Ops;

namespace HartsyInference.LLM.Inkling2;

/// <summary>GQA with query-dependent sinks, learned distance bias and causal K/V and output convolutions.</summary>
internal sealed class Inkling2Attention
{
    private readonly Inkling2Config _cfg;
    private readonly bool _local;
    private readonly Tensor _q, _k, _v, _o, _gate, _qClip, _rel, _relClip, _bias, _sink, _kConv, _vConv, _post;
    private readonly Tensor? _kDynamic, _vDynamic;

    internal Inkling2Attention(int layer, Inkling2Config c, IReadOnlyDictionary<string, Tensor> weights)
    {
        _cfg = c;
        _local = c.Sliding[layer];
        int h = c.HiddenSize;
        Tensor Get(string name, int rows, int width) => Weight(weights, $"blk.{layer}.attn_{name}.weight", rows, width);
        _q = Get("q", c.QueryWidth, h);
        _k = Get("k", c.KvWidth, h);
        _v = Get("v", c.KvWidth, h);
        _o = Get("output", h, c.QueryWidth);
        _gate = Get("gate", c.QueryWidth, h);
        _qClip = Get("q_clip", c.NumHeads, c.HeadDim);
        _rel = Get("rel", c.NumHeads * c.RelativeDim, h);
        _relClip = Get("rel_clip", c.NumHeads, c.RelativeDim);
        _bias = Get("rel_bias", _local ? c.Window : c.Extent, c.RelativeDim);
        _sink = Get("sink_proj", c.NumHeads, h);
        _kConv = Get("k_conv", c.KvWidth, c.ConvSize);
        _vConv = Get("v_conv", c.KvWidth, c.ConvSize);
        _post = Get("post_conv", h, c.ConvSize);
        if (!_local)
        {
            _kDynamic = Get("k_conv_proj", c.KvHeads * c.ConvSize, h);
            _vDynamic = Get("v_conv_proj", c.KvHeads * c.ConvSize, h);
        }
    }

    internal void Forward(IBackend backend, Inkling2Sequence.Visit state, int start, Tensor qInput, Tensor kInput, Tensor vInput, Tensor output)
    {
        using Tensor q = Linear(backend, qInput, _q);
        using Tensor k = Linear(backend, kInput, _k);
        using Tensor v = Linear(backend, vInput, _v);
        using Tensor rel = Linear(backend, qInput, _rel);
        using Tensor sinks = Linear(backend, qInput, _sink);
        using Tensor gate = Linear(backend, qInput, _gate);
        using Tensor? kt = _kDynamic is null ? null : Linear(backend, kInput, _kDynamic);
        using Tensor? vt = _vDynamic is null ? null : Linear(backend, vInput, _vDynamic);
        state.Convolve(k, _kConv, kt, start, 0, _cfg.HeadDim);
        state.Convolve(v, _vConv, vt, start, _cfg.KvWidth, _cfg.HeadDim);
        using Tensor heads = new(q.Shape, DType.F32);
        Attend(state, start, q, k, v, rel, sinks, gate, heads);
        using Tensor projected = Linear(backend, heads, _o);
        projected.AsReadOnlySpan<float>().CopyTo(output.AsSpan<float>());
        state.Convolve(output, _post, null, start, 2 * _cfg.KvWidth, _cfg.HiddenSize);
    }

    private void Attend(Inkling2Sequence.Visit state, int start, Tensor q, Tensor k, Tensor v, Tensor rel, Tensor sinks, Tensor gate, Tensor output)
    {
        Inkling2Config c = _cfg;
        int rows = (int)q.Shape[0], d = c.HeadDim, r = c.RelativeDim;
        int extent = _local ? c.Window : c.Extent;
        float factor = 1f / MathF.Sqrt(d);
        using Tensor scratch = new(new TensorShape(_local ? Math.Min(start + rows, c.Window) : start + rows), DType.F32);
        Span<float> scores = scratch.AsSpan<float>();
        ReadOnlySpan<float> qScale = _qClip.AsReadOnlySpan<float>(), relScale = _relClip.AsReadOnlySpan<float>();
        ReadOnlySpan<float> bias = _bias.AsReadOnlySpan<float>(), sink = sinks.AsReadOnlySpan<float>(), gates = gate.AsReadOnlySpan<float>();
        for (int row = 0; row < rows; row++)
        {
            int position = start + row, first = _local ? Math.Max(0, position + 1 - c.Window) : 0;
            float tau = _local ? 1f : 1f + c.ScaleAlpha * MathF.Log(MathF.Max(1, (position + 1f) / c.ScaleFloor));
            Span<float> kv = state.Append(position);
            for (int head = 0; head < c.KvHeads; head++)
            {
                int off = row * c.KvWidth + head * d;
                Span<float> key = kv.Slice(head * d, d);
                k.AsReadOnlySpan<float>().Slice(off, d).CopyTo(key);
                Clip(key, default, c.QkClip, 1f);
                Normalize(v.AsReadOnlySpan<float>().Slice(off, d), kv.Slice(c.KvWidth + head * d, d), c.Epsilon);
            }
            for (int head = 0; head < c.NumHeads; head++)
            {
                int index = row * c.NumHeads + head;
                int channel = head / (c.NumHeads / c.KvHeads) * d;
                Span<float> query = q.AsSpan<float>().Slice(index * d, d);
                Span<float> relative = rel.AsSpan<float>().Slice(index * r, r);
                Clip(query, qScale.Slice(head * d, d), c.QkClip, tau);
                Clip(relative, relScale.Slice(head * r, r), c.RelativeClip, tau);
                float max = sink[index];
                for (int j = first; j <= position; j++)
                {
                    int distance = position - j;
                    float logit = HostMath.Dot(query, state.Read(j, channel, d)) * factor;
                    if (distance < extent) logit += HostMath.Dot(relative, bias.Slice(distance * r, r));
                    scores[j - first] = logit;
                    max = MathF.Max(max, logit);
                }
                float total = MathF.Exp(sink[index] - max);
                Span<float> result = output.AsSpan<float>().Slice(index * d, d);
                result.Clear();
                for (int j = first; j <= position; j++)
                {
                    float p = MathF.Exp(scores[j - first] - max);
                    total += p;
                    ReadOnlySpan<float> value = state.Read(j, c.KvWidth + channel, d);
                    for (int i = 0; i < d; i++) result[i] += p * value[i];
                }
                for (int i = 0; i < d; i++)
                    result[i] = result[i] / total / (1 + MathF.Exp(-gates[index * d + i]));
            }
        }
    }

    private static void Clip(Span<float> data, ReadOnlySpan<float> weight, float clip, float tau)
    {
        if (!weight.IsEmpty)
            for (int i = 0; i < data.Length; i++) data[i] *= weight[i];
        float scale = tau * clip / MathF.Max(clip, MathF.Sqrt(HostMath.Dot(data, data)));
        for (int i = 0; i < data.Length; i++) data[i] *= scale;
    }
}
