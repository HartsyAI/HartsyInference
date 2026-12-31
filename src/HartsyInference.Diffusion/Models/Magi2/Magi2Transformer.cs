using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;
using static HartsyInference.Diffusion.Models.Magi2.Magi2Block;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>One denoising pass on packed token rows. The caller owns the checkpoint and all input and output tensors.</summary>
internal sealed class Magi2Transformer(ShardedSafeTensorSet source, bool packed, Magi2Residency? residency = null)
{
    private static readonly RopeFrequencyPlan Frequencies = RopeFrequencyPlan.Create(new RopeSpec
    {
        AxisDims = [24, 24, 24, 24],
        Theta = 10000,
    });

    /// <summary>Modality ids are video 0, audio 1, text 2. Text rows are compact in original order.
    /// Only text padding may follow the valid prefix. Output is zero on text rows and unused video channels.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor latents, Tensor? text, Tensor coords,
        ReadOnlySpan<int> modality, Tensor time, int valid, CancellationToken cancel = default,
        long readAheadBytes = 0, Action<string, Tensor>? observe = null)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfNegative(readAheadBytes);
        int count = modality.Length;
        Check(latents, count, 64);
        Check(output, count, 64);
        Check(coords, count, 10);
        Check(time, count, 64);
        int[] order = Order(modality, valid, out int[] sizes);
        if (sizes[2] > 0 || text is not null)
        {
            ArgumentNullException.ThrowIfNull(text);
            Check(text, sizes[2] + count - valid, 5120);
        }
        backend.OffloadActivation(coords);
        using Tensor cos = new(new TensorShape(valid, 96), DType.F32);
        using Tensor sin = new(cos.Shape, DType.F32);
        BuildRope(coords, order, cos, sin);
        using Tensor states = new(new TensorShape(valid, Streams, Width), DType.F32);
        using Tensor scratch = new(states.Shape, DType.F32);
        using Tensor flat = states.Reshape(new TensorShape(valid, Channels));
        backend.OffloadActivation(latents);
        backend.OffloadActivation(time);
        if (text is not null)
            backend.OffloadActivation(text);
        Adapt(backend, flat, latents, text, order, sizes, embed: true);
        for (int i = 0; i < valid; i++)
            time.AsReadOnlySpan<float>().Slice(order[i] * 64, 64).CopyTo(flat.AsSpan<float>().Slice(i * Channels, 64));
        Magi2ExpertLayer.RoundInPlace(backend, states);
        observe?.Invoke("embedded", states);
        using TensorReadAhead<Magi2ExpertRead>? reader = readAheadBytes >= Magi2ExpertLayer.ReadAheadBytes
            ? new TensorReadAhead<Magi2ExpertRead>(static request => request.Load())
            : null;
        for (int i = 0; i < 40; i++)
            new Magi2Block(source, i, packed, backend, sizes, residency).Forward(states, scratch, cos, sin, cancel, reader, observe);
        backend.OffloadActivation(states);
        backend.OffloadActivation(output);
        output.AsSpan<float>().Clear();
        Adapt(backend, flat, output, null, order, sizes, embed: false);
    }

    private static void Check(Tensor x, int rows, int width)
    {
        if (x.DType != DType.F32 || x.Shape != new TensorShape(rows, width))
            throw new ArgumentException($"Expected F32 [{rows}, {width}], got {x.DType} {x.Shape}.");
    }

    internal static int[] Order(ReadOnlySpan<int> modality, int valid, out int[] sizes)
    {
        if (valid < 1 || valid > modality.Length)
            throw new ArgumentOutOfRangeException(nameof(valid));
        sizes = new int[3];
        for (int i = 0; i < modality.Length; i++)
        {
            if ((uint)modality[i] > 2 || (i >= valid && modality[i] != 2))
                throw new ArgumentException("Invalid MAGI-2 modality or non-text padding.", nameof(modality));
            if (i < valid)
                sizes[modality[i]]++;
        }
        Span<int> cursor = [0, sizes[0], sizes[0] + sizes[1]];
        int[] order = new int[valid];
        for (int i = 0; i < valid; i++)
            order[cursor[modality[i]]++] = i;
        return order;
    }

    internal static void BuildRope(Tensor coords, int[] order, Tensor cos, Tensor sin)
    {
        float[] positions = Positions(coords.AsReadOnlySpan<float>(), order);
        MultiAxisRopeTables.BuildRows(Frequencies, positions, order.Length, RopeAngleOrder.MultiplyByInverse,
            RopeTableLayout.RotateHalf, 96, RopeTablePadding.Identity, cos.AsSpan<float>(), sin.AsSpan<float>());
    }

    internal static float[] Positions(ReadOnlySpan<float> coords, int[] order)
    {
        float[] positions = new float[checked(order.Length * 4)];
        for (int i = 0; i < order.Length; i++)
        {
            ReadOnlySpan<float> row = coords.Slice(order[i] * 10, 10);
            positions[4 * i] = row[0];
            for (int axis = 1; axis <= 3; axis++)
            {
                float size = row[axis + 3] - 1;
                float reference = row[axis + 6] - 1;
                float scale = size == 0 && reference == 0 ? 1 : reference / size;
                positions[4 * i + axis] = (row[axis] - (axis == 1 ? 0 : size / 2)) * scale;
            }
        }
        return positions;
    }

    private void Adapt(IBackend backend, Tensor flat, Tensor latents, Tensor? text, int[] order, int[] sizes, bool embed)
    {
        int start = 0;
        for (int group = 0; group < (embed ? 3 : 2); group++)
        {
            int count = sizes[group];
            if (count == 0)
                continue;
            (string name, int width) = group switch { 0 => ("video", 48), 1 => ("audio", 64), _ => ("text", 5120) };
            string key = embed ? $"pre_adapter.{name}_embedder" : $"post_adapter.final_linear_{name}";
            TensorShape shape = embed ? new(Channels, width) : new(width, Channels);
            Magi2ExpertMatrix.Require(source, key + ".weight", shape, DType.F32);
            using Tensor weights = source.ReadTensor(key + ".weight");
            using Tensor rows = flat.SliceRows(start, count);
            using Tensor values = new(new TensorShape(count, width), DType.F32);
            if (embed)
            {
                Magi2ExpertMatrix.Require(source, key + ".bias", new TensorShape(Channels), DType.F32);
                using Tensor bias = source.ReadTensor(key + ".bias");
                if (group == 2)
                    text!.AsReadOnlySpan<float>()[..(count * width)].CopyTo(values.AsSpan<float>());
                else
                    for (int i = 0; i < count; i++)
                        latents.AsReadOnlySpan<float>().Slice(order[start + i] * 64, width).CopyTo(values.AsSpan<float>()[(i * width)..]);
                backend.Linear(rows, values, weights, bias);
                backend.OffloadActivation(rows);
            }
            else
            {
                using Tensor normalized = new(rows.Shape, DType.F32);
                backend.NormModulate(NormModulateCall.Rows(normalized, rows, NormKind.RmsNorm, 1e-6f));
                backend.Linear(values, normalized, weights, null);
                backend.OffloadActivation(values);
                for (int i = 0; i < count; i++)
                    values.AsReadOnlySpan<float>().Slice(i * width, width).CopyTo(latents.AsSpan<float>()[(order[start + i] * 64)..]);
            }
            start += count;
        }
    }
}
