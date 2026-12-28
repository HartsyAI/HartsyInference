using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Native sparse MQA cache rows with E4M3 keys and values and per-128 F32 power-of-two scales.</summary>
internal sealed class Mistral5Fp8KvCache : IDisposable
{
    internal const int HeadSize = 256;
    private const int GroupSize = 128;
    private const int ScaleCount = 2 * HeadSize / GroupSize;
    internal const int RowBytes = 2 * HeadSize + ScaleCount * sizeof(float);
    private readonly Tensor _rows;

    internal Mistral5Fp8KvCache(int capacity)
    {
        _rows = new(new TensorShape(capacity, RowBytes), DType.U8);
        try
        {
            _ = _rows.AsRef();
        }
        catch
        {
            _rows.Dispose();
            throw;
        }
    }

    internal void Append(int position, Tensor keys, Tensor values)
    {
        ReadOnlySpan<float> key = keys.AsReadOnlySpan<float>(), value = values.AsReadOnlySpan<float>();
        Span<byte> rows = _rows.AsSpan<byte>().Slice(checked(position * RowBytes));
        for (int i = 0; i < key.Length / HeadSize; i++)
        {
            WriteRow(rows.Slice(i * RowBytes, RowBytes), key.Slice(i * HeadSize, HeadSize), value.Slice(i * HeadSize, HeadSize));
        }
    }

    internal void Gather(Tensor keys, Tensor values, ReadOnlySpan<int> indices)
    {
        ReadOnlySpan<byte> rows = _rows.AsReadOnlySpan<byte>();
        Span<float> key = keys.AsSpan<float>(), value = values.AsSpan<float>();
        for (int i = 0; i < key.Length / HeadSize; i++)
        {
            int source = indices.IsEmpty ? i : indices[i];
            ReadOnlySpan<byte> row = rows.Slice(source * RowBytes, RowBytes);
            ReadOnlySpan<float> scales = MemoryMarshal.Cast<byte, float>(row[(2 * HeadSize)..]);
            DecodeGroups(row[..HeadSize], scales[..(ScaleCount / 2)], key.Slice(i * HeadSize, HeadSize));
            DecodeGroups(row.Slice(HeadSize, HeadSize), scales[(ScaleCount / 2)..], value.Slice(i * HeadSize, HeadSize));
        }
    }

    internal static void WriteRow(Span<byte> row, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        Span<float> scales = MemoryMarshal.Cast<byte, float>(row[(2 * HeadSize)..]);
        EncodeGroups(row[..HeadSize], scales[..(ScaleCount / 2)], key);
        EncodeGroups(row.Slice(HeadSize, HeadSize), scales[(ScaleCount / 2)..], value);
    }

    private static void EncodeGroups(Span<byte> codes, Span<float> scales, ReadOnlySpan<float> source)
    {
        for (int g = 0; g < scales.Length; g++)
        {
            int start = g * GroupSize;
            ReadOnlySpan<float> group = source.Slice(start, GroupSize);
            float max = 0f;
            foreach (float value in group)
                max = MathF.Max(max, MathF.Abs(Bf16(value)));

            uint bits = BitConverter.SingleToUInt32Bits(max / 448f);
            float scale = BitConverter.UInt32BitsToSingle((bits + 0x007F_FFFFu) & 0x7F80_0000u);
            scales[g] = scale;
            float factor = scale == 0f ? 0f : 1f / scale;
            for (int i = 0; i < group.Length; i++)
            {
                float quantized = Math.Clamp(Bf16(group[i]) * factor, -448f, 448f);
                codes[start + i] = LatentCodec.EncodeE4M3(quantized);
            }
        }
    }

    private static void DecodeGroups(ReadOnlySpan<byte> codes, ReadOnlySpan<float> scales, Span<float> output)
    {
        for (int g = 0; g < scales.Length; g++)
        {
            int start = g * GroupSize;
            float scale = scales[g];
            for (int i = 0; i < GroupSize; i++)
                output[start + i] = LatentCodec.DecodeE4M3(codes[start + i]) * scale;
        }
    }

    private static float Bf16(float value) => BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(value));

    /// <inheritdoc />
    public void Dispose() => _rows.Dispose();
}
