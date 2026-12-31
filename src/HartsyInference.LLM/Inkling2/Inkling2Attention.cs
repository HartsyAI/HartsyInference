using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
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

    internal void Forward(IBackend backend, Inkling2Sequence.Visit state, int start, Tensor qInput, Tensor kInput, Tensor vInput,
        Tensor output, CancellationToken cancel = default)
    {
        long rows = qInput.Shape[0];
        using Tensor q = new(new TensorShape(rows, _q.Shape[0]), DType.F32);
        using Tensor rel = new(new TensorShape(rows, _rel.Shape[0]), DType.F32);
        using Tensor sinks = new(new TensorShape(rows, _sink.Shape[0]), DType.F32);
        using Tensor gate = new(q.Shape, DType.F32);
        // CUDA shares one Q8_1 activation quantization across up to four Q8_0 projections for short batches.
        bool cuda = backend.Device.IsCuda, decode = cuda && rows <= 4;
        if (decode && _q.DType == DType.Q8_0 && _rel.DType == DType.Q8_0 && _sink.DType == DType.Q8_0 && _gate.DType == DType.Q8_0)
        {
            backend.LinearMulti(qInput, [new(q, _q, null), new(rel, _rel, null), new(sinks, _sink, null), new(gate, _gate, null)]);
        }
        else
        {
            using Tensor? resident = cuda ? ProjectionOps.MakeResident(backend, qInput) : null;
            Tensor queryInput = resident ?? qInput;
            backend.Linear(q, queryInput, _q, null);
            backend.Linear(rel, queryInput, _rel, null);
            backend.Linear(sinks, queryInput, _sink, null);
            backend.Linear(gate, queryInput, _gate, null);
        }
        using Tensor k = new(new TensorShape(rows, _k.Shape[0]), DType.F32);
        using Tensor v = new(k.Shape, DType.F32);
        using Tensor? kt = _kDynamic is null ? null : new(new TensorShape(rows, _kDynamic.Shape[0]), DType.F32);
        using Tensor? vt = _vDynamic is null ? null : new(new TensorShape(rows, _vDynamic.Shape[0]), DType.F32);
        if (decode && kt is not null && vt is not null && _k.DType == DType.Q8_0 && _v.DType == DType.Q8_0 &&
            _kDynamic!.DType == DType.Q8_0 && _vDynamic!.DType == DType.Q8_0)
        {
            // K and V have distinct normalization and loop inputs. Only their own convolution taps share them.
            backend.LinearMulti(kInput, [new(k, _k, null), new(kt, _kDynamic!, null)]);
            backend.LinearMulti(vInput, [new(v, _v, null), new(vt, _vDynamic!, null)]);
        }
        else
        {
            backend.Linear(k, kInput, _k, null);
            backend.Linear(v, vInput, _v, null);
            if (kt is not null) backend.Linear(kt, kInput, _kDynamic!, null);
            if (vt is not null) backend.Linear(vt, vInput, _vDynamic!, null);
        }
        state.Convolve(k, _kConv, kt, start, 0, _cfg.HeadDim);
        state.Convolve(v, _vConv, vt, start, _cfg.KvWidth, _cfg.HeadDim);
        using Tensor heads = new(q.Shape, DType.F32);
        Attend(backend, state, start, q, k, v, rel, sinks, gate, heads, cancel);
        using Tensor projected = Linear(backend, heads, _o);
        projected.AsReadOnlySpan<float>().CopyTo(output.AsSpan<float>());
        state.Convolve(output, _post, null, start, 2 * _cfg.KvWidth, _cfg.HiddenSize);
    }

    /// <summary>Clip projected queries in place, append convolved K/V rows and compute the gated attention heads.</summary>
    internal void Attend(IBackend backend, Inkling2Sequence.Visit state, int start, Tensor q, Tensor k, Tensor v, Tensor rel, Tensor sinks,
        Tensor gate, Tensor output, CancellationToken cancel)
    {
        Inkling2Config c = _cfg;
        int rows = (int)q.Shape[0], d = c.HeadDim, r = c.RelativeDim, kvWidth = c.KvWidth;
        ReadOnlySpan<float> keys = k.AsReadOnlySpan<float>(), values = v.AsReadOnlySpan<float>();
        Span<float> queries = q.AsSpan<float>(), relatives = rel.AsSpan<float>();
        ReadOnlySpan<float> qScale = _qClip.AsReadOnlySpan<float>(), relScale = _relClip.AsReadOnlySpan<float>();
        // The local ring holds a full chunk beyond the window, so the last write preserves the first query's keys.
        for (int row = 0; row < rows; row++)
        {
            cancel.ThrowIfCancellationRequested();
            Span<float> kv = state.Append(start + row);
            for (int head = 0; head < c.KvHeads; head++)
            {
                int off = row * kvWidth + head * d;
                Span<float> key = kv.Slice(head * d, d);
                keys.Slice(off, d).CopyTo(key);
                Clip(key, default, c.QkClip, 1f);
                Normalize(values.Slice(off, d), kv.Slice(kvWidth + head * d, d), c.Epsilon);
            }
            float tau = _local ? 1f : 1f + c.ScaleAlpha * MathF.Log(MathF.Max(1, (start + row + 1f) / c.ScaleFloor));
            for (int head = 0; head < c.NumHeads; head++)
            {
                int index = row * c.NumHeads + head;
                Clip(queries.Slice(index * d, d), qScale.Slice(head * d, d), c.QkClip, tau);
                Clip(relatives.Slice(index * r, r), relScale.Slice(head * r, r), c.RelativeClip, tau);
            }
        }
        int columns = _local ? Math.Min(start + rows, c.Window) : start + rows;
        int first = _local ? Math.Max(0, start + 1 - c.Window) : 0;
        int positions = start + rows - first;
        if (backend.Device.IsCuda && d == 128 && r == 16 && c.NumHeads == 24 && c.KvHeads == 8 &&
            rows >= 64 && columns >= 256 && positions <= 32768)
        {
            using Tensor history = new(new TensorShape(positions, 2 * kvWidth), DType.F32);
            state.CopyHistory(first, positions, history.AsSpan<float>(), cancel);
            if (backend.TryRelativeAttentionPrefill(output, q, history, rel, _bias, sinks, gate, _local ? c.Window : 0))
                return;
        }
        long work = 2L * rows * c.QueryWidth * columns;
        // Decode has one row. Split long histories by whole K/V heads so related queries stay together.
        int partitions = rows == 1 && columns >= 256 ? Math.Min(4, c.KvHeads) : rows >= 8 ? rows : 1;
        int workers = partitions == 1 || work < 2 * CpuParallel.MinWorkForParallel ? 1
            : (int)Math.Min(Math.Min(partitions, CpuParallel.MaxThreads), work / CpuParallel.MinWorkForParallel);
        using Tensor scratch = new(new TensorShape(workers, columns), DType.F32);
        if (workers == 1)
        {
            AttendRows(state, start, q, rel, sinks, gate, output, scratch.AsSpan<float>(), 0, 1, cancel);
            return;
        }
        // Resolve lazy host storage and CUDA transfers on the calling thread before sharing the tensors.
        _ = sinks.AsReadOnlySpan<float>();
        _ = gate.AsReadOnlySpan<float>();
        _ = _bias.AsReadOnlySpan<float>();
        _ = output.AsSpan<float>();
        _ = scratch.AsSpan<float>();
        CpuParallel.For(workers, work, (Owner: this, state, start, q, rel, sinks, gate, output, scratch, columns, workers, cancel),
            static (worker, job) => job.Owner.AttendRows(job.state, job.start, job.q, job.rel, job.sinks, job.gate, job.output,
                job.scratch.AsSpan<float>().Slice(worker * job.columns, job.columns), worker, job.workers, job.cancel));
    }

    private void AttendRows(Inkling2Sequence.Visit state, int start, Tensor q, Tensor rel, Tensor sinks, Tensor gate,
        Tensor output, Span<float> scores, int worker, int workers, CancellationToken cancel)
    {
        Inkling2Config c = _cfg;
        int rows = (int)q.Shape[0], d = c.HeadDim, r = c.RelativeDim;
        int kvWidth = c.KvWidth, stride = 2 * kvWidth, groupSize = c.NumHeads / c.KvHeads;
        int extent = _local ? c.Window : c.Extent;
        float factor = 1f / MathF.Sqrt(d);
        ReadOnlySpan<float> queries = q.AsReadOnlySpan<float>(), relatives = rel.AsReadOnlySpan<float>();
        Span<float> results = output.AsSpan<float>();
        ReadOnlySpan<float> bias = _bias.AsReadOnlySpan<float>(), sink = sinks.AsReadOnlySpan<float>(), gates = gate.AsReadOnlySpan<float>();
        int firstHead = rows == 1 ? (int)((long)worker * c.KvHeads / workers) * groupSize : 0;
        int endHead = rows == 1 ? (int)((long)(worker + 1) * c.KvHeads / workers) * groupSize : c.NumHeads;
        for (int row = rows == 1 ? 0 : worker; row < rows; row += workers)
        {
            cancel.ThrowIfCancellationRequested();
            int position = start + row, first = _local ? Math.Max(0, position + 1 - c.Window) : 0;
            for (int head = firstHead; head < endHead; head++)
            {
                int index = row * c.NumHeads + head;
                int channel = head / groupSize * d;
                ReadOnlySpan<float> query = queries.Slice(index * d, d);
                ReadOnlySpan<float> relative = relatives.Slice(index * r, r);
                float max = sink[index];
                for (int j = first; j <= position;)
                {
                    ReadOnlySpan<float> page = state.ReadPage(j, out int available);
                    int count = Math.Min(available, position - j + 1);
                    for (int i = 0; i < count; i++, j++)
                    {
                        int distance = position - j;
                        float logit = HostMath.Dot(query, page.Slice(i * stride + channel, d)) * factor;
                        if (distance < extent) logit += HostMath.Dot(relative, bias.Slice(distance * r, r));
                        scores[j - first] = logit;
                        max = MathF.Max(max, logit);
                    }
                }
                float total = MathF.Exp(sink[index] - max);
                Span<float> result = results.Slice(index * d, d);
                result.Clear();
                for (int j = first; j <= position;)
                {
                    ReadOnlySpan<float> page = state.ReadPage(j, out int available);
                    int count = Math.Min(available, position - j + 1);
                    for (int i = 0; i < count; i++, j++)
                    {
                        float p = MathF.Exp(scores[j - first] - max);
                        total += p;
                        AccumulateValue(result, page.Slice(i * stride + kvWidth + channel, d), p);
                    }
                }
                for (int i = 0; i < d; i++)
                    result[i] = result[i] / total / (1 + MathF.Exp(-gates[index * d + i]));
            }
        }
    }

    /// <summary>Vectorize across head channels so each channel still sums tokens in causal order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void AccumulateValue(Span<float> result, ReadOnlySpan<float> value, float probability)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && result.Length >= Vector<float>.Count)
        {
            Span<Vector<float>> target = MemoryMarshal.Cast<float, Vector<float>>(result);
            ReadOnlySpan<Vector<float>> source = MemoryMarshal.Cast<float, Vector<float>>(value);
            Vector<float> scale = new(probability);
            for (int block = 0; block < target.Length; block++) target[block] += scale * source[block];
            i = target.Length * Vector<float>.Count;
        }
        for (; i < result.Length; i++) result[i] += probability * value[i];
    }

    private static void Clip(Span<float> data, ReadOnlySpan<float> weight, float clip, float tau)
    {
        if (!weight.IsEmpty)
            for (int i = 0; i < data.Length; i++) data[i] *= weight[i];
        float scale = tau * clip / MathF.Max(clip, MathF.Sqrt(HostMath.Dot(data, data)));
        for (int i = 0; i < data.Length; i++) data[i] *= scale;
    }
}
