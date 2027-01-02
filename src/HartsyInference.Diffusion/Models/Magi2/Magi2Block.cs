using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;
using static HartsyInference.Diffusion.Models.Magi2.Magi2ExpertLayer;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>One MAGI-2 residual block over sorted, unpadded video, audio and text rows.</summary>
internal sealed class Magi2Block(ShardedSafeTensorSet source, int layer, bool packed, IBackend backend, int[] sizes, Magi2Residency? residency)
{
    internal const int Width = 6144;
    internal const int Streams = 4;
    internal const int Channels = Width * Streams;
    private const int Heads = 64;
    private const int KvHeads = 8;
    private const int Dim = 128;
    private const int Query = Heads * Dim;
    private const int Kv = KvHeads * Dim;
    private readonly string _prefix = $"block.layers.{layer}.";
    private readonly int _groups = layer is >= 2 and <= 37 ? 1 : 3;

    /// <summary>Run both sublayers. The scratch and residual buffers must be distinct.</summary>
    internal void Forward(Tensor states, Tensor scratch, Tensor cos, Tensor sin, CancellationToken cancel,
        TensorReadAhead<Magi2ExpertRead>? reader, Action<string, Tensor>? observe)
    {
        cancel.ThrowIfCancellationRequested();
        Mix(scratch, states, "mhc_attn.", (y, x) => Attention(y, x, cos, sin));
        observe?.Invoke($"attention.{layer}", scratch);
        cancel.ThrowIfCancellationRequested();
        Mix(states, scratch, "mhc_mlp.", (y, x) =>
        {
            if (_groups == 1)
            {
                using Tensor input = new(x.Shape, DType.BF16);
                using Tensor output = new(y.Shape, DType.BF16);
                backend.CastToBf16(input, x);
                new Magi2MoeLayer(source, layer, packed).Forward(backend, output, input, sizes, cancel,
                    reader: reader, residency: residency);
                backend.CastToF32(y, output);
                return;
            }
            using Tensor normalized = new(x.Shape, DType.F32);
            Normalize(backend, source, _prefix + "mlp.pre_norm.weight", normalized, x, sizes, Width);
            Magi2Projection up = new(source, _prefix + "mlp.gate_up_proj", 32768, Width, 3, packed);
            Magi2Projection down = new(source, _prefix + "mlp.down_proj", Width, 16384, 3, packed);
            Groups(backend, y, normalized, sizes, (target, rows, group) =>
                Magi2MoeLayer.Expert(backend, target, rows, up, down, group, cancel));
        });
        observe?.Invoke($"layer.{layer}", states);
    }

    private void Mix(Tensor output, Tensor states, string name, Action<Tensor, Tensor> branch)
    {
        using StageProfiler.Scope timing = StageProfiler.Enabled
            ? StageProfiler.Begin(backend, $"magi2.layer.{layer}", name.TrimEnd('.')) : default;
        long count = states.Shape[0];
        using Tensor flat = states.Reshape(new TensorShape(count, Channels));
        using Tensor normalized = new(flat.Shape, DType.F32);
        backend.NormModulate(NormModulateCall.Rows(normalized, flat, NormKind.RmsNorm, 1e-6f));
        using Tensor logits = new(new TensorShape(count, 24), DType.F32);
        Linear(logits, normalized, name + "proj", quantizable: false);
        using Tensor scale = new(new TensorShape(3), DType.F32);
        scale.AsSpan<float>().Fill(1);
        using Tensor bias = source.ReadTensor(_prefix + name + "bias");
        using Tensor pre = new(new TensorShape(count, Streams), DType.F32);
        using Tensor post = new(pre.Shape, DType.F32);
        using Tensor comb = new(new TensorShape(count, Streams, Streams), DType.F32);
        backend.HcSplitSinkhorn(pre, post, comb, logits, scale, bias, Streams, 20, 1e-12f, 1e-12f, 2);
        RoundInPlace(backend, pre);
        RoundInPlace(backend, post);
        // The shared Sinkhorn ends on columns. MAGI finishes on rows and stores [destination, source].
        backend.OffloadActivation(comb);
        FinishMix(comb.AsSpan<float>());
        RoundInPlace(backend, comb);
        using Tensor x = new(new TensorShape(count, Width), DType.F32);
        using Tensor y = new(x.Shape, DType.F32);
        backend.HcPreMix(x, states, pre);
        RoundInPlace(backend, x);
        branch(y, x);
        backend.HcPostMix(output, y, states, post, comb);
        RoundInPlace(backend, output);
    }

    internal static void FinishMix(Span<float> values)
    {
        for (int offset = 0; offset < values.Length; offset += Streams * Streams)
        {
            Span<float> matrix = values.Slice(offset, Streams * Streams);
            for (int i = 0; i < Streams; i++)
            {
                Span<float> row = matrix.Slice(i * Streams, Streams);
                float sum = row[0] + row[1] + row[2] + row[3] + 1e-12f;
                for (int j = 0; j < Streams; j++)
                    row[j] /= sum;
                for (int j = 0; j < i; j++)
                    (row[j], matrix[j * Streams + i]) = (matrix[j * Streams + i], row[j]);
            }
        }
    }

    private void Attention(Tensor output, Tensor input, Tensor cos, Tensor sin)
    {
        int count = checked((int)input.Shape[0]);
        int[] partitions = _groups == 1 ? [count] : sizes;
        using Tensor x = new(input.Shape, DType.F32);
        Normalize(backend, source, _prefix + "attention.pre_norm.weight", x, input, partitions, Width);
        using Tensor gates = new(new TensorShape(count, Heads), DType.F32);
        Linear(gates, x, "attention.linear_g", quantizable: false);
        using Tensor qkv = new(new TensorShape(count, Query + 2 * Kv), DType.F32);
        Linear(qkv, x, "attention.linear_qkv");
        using Tensor q = new(new TensorShape(1, Heads, count, Dim), DType.F32);
        using Tensor k = new(new TensorShape(1, KvHeads, count, Dim), DType.F32);
        using Tensor v = new(k.Shape, DType.F32);
        Prepare(q, 0, Heads, "q");
        Prepare(k, Query, KvHeads, "k");
        Prepare(v, Query + Kv, KvHeads, null);
        using Tensor sinks = source.ReadTensor(_prefix + "attention.sinks");
        using Tensor rows = new(new TensorShape(count, Query), DType.F32);
        // FlashAttention rounds its output before the sink takes softmax mass. Fusing the sink loses that BF16 boundary.
        using Tensor mass = new(new TensorShape(1, Heads, count), DType.F32);
        Attend(backend, rows, mass, q, k, v);
        RoundInPlace(backend, rows);
        backend.Scale(sinks, sinks, -1);
        backend.BroadcastAdd(mass, sinks, Heads, count);
        backend.Sigmoid(mass, mass);
        using Tensor perHead = new(gates.Shape, DType.F32);
        backend.Transpose2D(perHead, mass, Heads, count);
        backend.GroupScale(rows, rows, perHead, GroupScaleSpec.PerGroup(Dim, Heads, GateFunction.Identity));
        RoundInPlace(backend, rows);
        backend.Sigmoid(gates, gates);
        backend.GroupScale(rows, rows, gates, GroupScaleSpec.PerGroup(Dim, Heads, GateFunction.Identity));
        RoundInPlace(backend, rows);
        Linear(output, rows, "attention.linear_proj");

        void Prepare(Tensor target, int offset, int heads, string? norm)
        {
            using Tensor part = new(new TensorShape(count, heads * Dim), DType.F32);
            backend.SliceLastDim(part, qkv, offset);
            if (norm is not null)
            {
                using Tensor normalized = new(part.Shape, DType.F32);
                Normalize(backend, source, _prefix + "attention." + norm + "_norm.weight", normalized, part, partitions, Dim, round: false);
                backend.Rotary(RotaryCall.Rows(normalized, cos, sin, count, heads, Dim, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, 96));
                RoundInPlace(backend, normalized);
                backend.Permute0213(target, normalized, count, heads, Dim);
                return;
            }
            backend.Permute0213(target, part, count, heads, Dim);
        }
    }

    /// <summary>Bound noncausal attention workspace by slicing queries only. Every row sees the full clip.</summary>
    internal static void Attend(IBackend backend, Tensor rows, Tensor mass, Tensor q, Tensor k, Tensor v, int queryLimit = 4096)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(queryLimit);
        int count = checked((int)q.Shape[2]);
        float scale = 1f / MathF.Sqrt(Dim);
        if (count <= queryLimit)
        {
            backend.Attention(AttentionCall.FromDecodeWithLengths(rows, q, k, v, [count], false, scale, mass));
            return;
        }

        for (int start = 0; start < count; start += queryLimit)
        {
            int length = Math.Min(queryLimit, count - start);
            using Tensor query = new(new TensorShape(1, Heads, length, Dim), DType.F32);
            using Tensor output = new(new TensorShape(length, Query), DType.F32);
            using Tensor lse = new(new TensorShape(1, Heads, length), DType.F32);
            backend.CopyStrided(query, q, StridedCopySpec.Gather(StridedView.Of(q.Shape).Slice(2, start, length)));
            backend.Attention(AttentionCall.FromDecodeWithLengths(output, query, k, v, [count], false, scale, lse));
            backend.CopyStrided(rows, output, StridedCopySpec.Scatter(StridedView.Of(rows.Shape).Slice(0, start, length)));
            backend.CopyStrided(mass, lse, StridedCopySpec.Scatter(StridedView.Of(mass.Shape).Slice(2, start, length)));
        }
    }

    private void Linear(Tensor output, Tensor input, string name, bool quantizable = true)
    {
        int columns = checked((int)input.Shape[1]);
        int rows = checked((int)output.Shape[1]);
        string key = _prefix + name;
        Magi2Projection? projection = quantizable ? new(source, key, rows, columns, _groups, packed) : null;
        if (!quantizable)
            Magi2ExpertMatrix.Require(source, key + ".weight", new TensorShape(_groups * rows, columns), DType.F32);
        Groups(backend, output, input, _groups == 1 ? [checked((int)input.Shape[0])] : sizes, (target, x, group) =>
        {
            using Tensor w = projection?.Read(group, backend) ??
                source.ReadCopy(key + ".weight", (long)group * rows * columns * sizeof(float), new TensorShape(rows, columns));
            backend.Linear(target, x, w, null);
        });
        if (quantizable)
            RoundInPlace(backend, output);
    }

    internal static void Normalize(IBackend backend, ShardedSafeTensorSet source, string key, Tensor output,
        Tensor input, ReadOnlySpan<int> sizes, int width, bool round = true)
    {
        Magi2ExpertMatrix.Require(source, key, new TensorShape(sizes.Length * width), DType.F32);
        Groups(backend, output, input, sizes, (target, rows, group) =>
        {
            using Tensor scale = source.ReadCopy(key, group * width * sizeof(float), new TensorShape(width));
            TensorShape shape = new(rows.ElementCount / width, width);
            using Tensor x = rows.Reshape(shape);
            using Tensor y = target.Reshape(shape);
            backend.NormModulate(new NormModulateCall(y, x, NormKind.RmsNorm, NormAxis.LastDim, 1e-6f, scale));
            backend.OffloadActivation(y);
        });
        if (round)
            RoundInPlace(backend, output);
    }

    internal static void Groups(IBackend backend, Tensor output, Tensor input, ReadOnlySpan<int> sizes, Action<Tensor, Tensor, int> apply)
    {
        backend.OffloadActivation(input);
        int row = 0;
        for (int group = 0; group < sizes.Length; group++)
        {
            if (sizes[group] == 0)
                continue;
            using Tensor rows = input.SliceRows(row, sizes[group]);
            using Tensor target = output.SliceRows(row, sizes[group]);
            apply(target, rows, group);
            backend.OffloadActivation(target);
            row += sizes[group];
        }
    }
}
