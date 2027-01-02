using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.DeFormer;

/// <summary>Execution of one four-second stereo segment. Weights and backend are owned by the caller.</summary>
internal sealed partial class DeFormerNetwork
{
    private const int Slots = 12;
    private const int Time = DeFormerSpectrum.Frames;
    private const int BatchRows = 8192;
    private readonly IBackend _backend;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly int _width;
    private readonly int _layers;

    internal DeFormerNetwork(IBackend backend, IReadOnlyDictionary<string, Tensor> weights)
    {
        _backend = backend;
        _weights = weights;
        _width = (int)weights["bottleneck.embed"].Shape[3];
        _layers = _width switch
        {
            512 => 6,
            768 => 12,
            _ => throw new InvalidDataException("Unsupported DeFormer slot width.")
        };
    }

    /// <summary>Apply both encoder levels, demix the joint representation and decode one source at a time.</summary>
    internal (float[] Left, float[] Right)[] Separate(float[] spectrum, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        // Small residuals in the quiet sources are sensitive to rounded matrix products.
        using ExactGemmScope exact = new(_backend);
        Level first = Encode(spectrum, 0, 4, 256, DeFormerSpectrum.Bins, out float[] encoded, cancel);
        Level second = Encode(encoded, 1, 256, _width, first.Bins, out float[] latent, cancel);
        float[] slots = Demix(latent, second.Bins, cancel);
        (float[] Left, float[] Right)[] result = new (float[], float[])[Slots];
        using Positions positions = new(2, Time);
        for (int slot = 0; slot < Slots; slot++)
        {
            cancel.ThrowIfCancellationRequested();
            float[] source = Contract(slots, slot, second.Bins * Time, cancel);
            float[] coarse = Fuse(source, second, 0, _width, positions, cancel);
            float[] up = Upsample("upsamplers.0", coarse, second, _width, 256, cancel);
            float[] fine = Fuse(up, first, 1, 256, positions, cancel);
            float[] packed = Upsample($"upsamplers.1.slots.{slot}", fine, first, 256, 4, cancel);
            result[slot] = DeFormerSpectrum.Decode(packed);
        }
        return result;
    }

    // Store [slot, frequency, time, channel] between blocks. Only complete attention groups are staged on the device.
    private float[] Demix(float[] latent, int bins, CancellationToken cancel)
    {
        int pixels = bins * Time;
        float[] slots = new float[Slots * pixels * _width];
        ReadOnlySpan<float> embedding = _weights["bottleneck.embed"].AsReadOnlySpan<float>();
        for (int i = 0; i < pixels; i += BatchRows)
        {
            cancel.ThrowIfCancellationRequested();
            int count = Math.Min(BatchRows, pixels - i);
            using Tensor input = new(new TensorShape(count, _width), DType.F32);
            latent.AsSpan(i * _width, count * _width).CopyTo(input.AsSpan<float>());
            using Tensor expanded = new(new TensorShape(count, Slots * _width), DType.F32);
            Project("bottleneck.expand", expanded, input);
            ReadOnlySpan<float> data = expanded.AsReadOnlySpan<float>();
            for (int j = 0; j < count; j++)
            {
                for (int k = 0; k < Slots; k++)
                {
                    int dst = (k * pixels + i + j) * _width;
                    int src = (j * Slots + k) * _width;
                    for (int d = 0; d < _width; d++) slots[dst + d] = data[src + d] + embedding[k * _width + d];
                }
            }
        }
        using Positions time = new(Slots, Time);
        using Positions freq = new(Slots, bins);
        for (int i = 0; i < _layers; i++)
        {
            string block = $"bottleneck.blocks.{i}";
            Axis(slots, bins, block + ".time_attn", time, acrossTime: true, cancel);
            // The MLP is row-local. CUDA can consume the complete frequency groups before the host transpose.
            string mlp = block + ".mlp";
            bool deviceMlp = _backend.Device.IsCuda;
            Axis(slots, bins, block + ".freq_attn", freq, acrossTime: false, cancel, deviceMlp ? mlp : null);
            if (deviceMlp) continue;
            for (int row = 0; row < pixels * Slots; row += BatchRows)
            {
                cancel.ThrowIfCancellationRequested();
                int count = Math.Min(BatchRows, pixels * Slots - row);
                using Tensor batch = new(new TensorShape(count, _width), DType.F32);
                Span<float> values = slots.AsSpan(row * _width, count * _width);
                values.CopyTo(batch.AsSpan<float>());
                FeedForward(mlp, batch);
                batch.AsReadOnlySpan<float>().CopyTo(values);
            }
        }
        return slots;
    }

    private void Axis(float[] slots, int bins, string name, Positions positions, bool acrossTime, CancellationToken cancel,
        string? mlp = null)
    {
        int groups = acrossTime ? bins : Time;
        int tokens = acrossTime ? Time : bins;
        int batchSize = Math.Max(1, BatchRows / (Slots * tokens));
        for (int start = 0; start < groups; start += batchSize)
        {
            cancel.ThrowIfCancellationRequested();
            int count = Math.Min(groups - start, batchSize);
            using Tensor rows = new(new TensorShape(count * Slots * tokens, _width), DType.F32);
            Transfer(rows.AsSpan<float>(), false);
            Attention(name, rows, positions);
            if (mlp is not null)
            {
                cancel.ThrowIfCancellationRequested();
                FeedForward(mlp, rows);
            }
            Transfer(rows.AsSpan<float>(), true);

            void Transfer(Span<float> values, bool writeBack)
            {
                int offset = 0;
                for (int b = start; b < start + count; b++)
                {
                    for (int slot = 0; slot < Slots; slot++)
                    {
                        for (int pos = 0; pos < tokens; pos += acrossTime ? tokens : 1)
                        {
                            int index = slot * bins * Time + (acrossTime ? b * Time : pos * Time + b);
                            int length = acrossTime ? tokens * _width : _width;
                            Span<float> region = slots.AsSpan(index * _width, length);
                            if (writeBack) values.Slice(offset, length).CopyTo(region);
                            else region.CopyTo(values[offset..]);
                            offset += length;
                        }
                    }
                }
            }
        }
    }

    private float[] Contract(float[] slots, int slot, int pixels, CancellationToken cancel)
    {
        float[] result = new float[pixels * _width];
        ReadOnlySpan<float> scale = _weights["bottleneck.affine_scale"].AsReadOnlySpan<float>().Slice(slot * _width, _width);
        ReadOnlySpan<float> shift = _weights["bottleneck.affine_shift"].AsReadOnlySpan<float>().Slice(slot * _width, _width);
        for (int i = 0; i < pixels; i += BatchRows)
        {
            cancel.ThrowIfCancellationRequested();
            int count = Math.Min(BatchRows, pixels - i);
            using Tensor input = new(new TensorShape(count, _width), DType.F32);
            slots.AsSpan((slot * pixels + i) * _width, count * _width).CopyTo(input.AsSpan<float>());
            using Tensor output = new(input.Shape, DType.F32);
            Project("bottleneck.contract", output, input);
            ReadOnlySpan<float> data = output.AsReadOnlySpan<float>();
            for (int j = 0; j < count; j++)
            {
                for (int d = 0; d < _width; d++) result[(i + j) * _width + d] = data[j * _width + d] * scale[d] + shift[d];
            }
        }
        return result;
    }
}
