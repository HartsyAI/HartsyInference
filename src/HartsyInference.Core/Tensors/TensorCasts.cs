namespace HartsyInference.Core.Tensors;

/// <summary>Host-side dtype-cast primitives shared across packages. Unlike backend-routed cast helpers (e.g. Diffusion's <c>DtypeCastHelper</c>), these never touch a backend and never dispose the source — safe for borrowed weights-dict tensors.</summary>
public static class TensorCasts
{
    // Checkpoint casts retain +/-480 for 0x7F and 0xFF. LatentCodec interprets those codes as E4M3FN NaNs.
    internal static float DecodeE4M3Weight(byte code)
    {
        int exponent = (code >> 3) & 15;
        int mantissa = code & 7;
        float magnitude = exponent == 0 ? mantissa / 512f
            : BitConverter.Int32BitsToSingle(((exponent + 120) << 23) | (mantissa << 20));
        return code < 128 ? magnitude : -magnitude;
    }

    /// <summary>Rounds to nearest even. Tensor casts saturate overflow to 448, latent quantization uses the NaN code.</summary>
    internal static byte EncodeE4M3(float value, bool saturate)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint sign = (bits >> 24) & 0x80u;
        float mag = MathF.Abs(value);
        if (saturate && mag >= 448f) return (byte)(sign | 0x7Eu);
        uint code;
        if (mag < 0.015625f) code = (uint)MathF.Round(mag * 512f, MidpointRounding.ToEven);
        else
        {
            uint m = bits & 0x7FFFFFFFu;
            uint rounded = (m + 0x7FFFFu + ((m >> 20) & 1u)) >> 20;
            code = rounded - 960u > 0x7Eu ? 0x7Fu : rounded - 960u;
        }
        return (byte)(sign | code);
    }

    /// <summary>Rounds directly to E5M2 with IEEE overflow. Rounding through Half first can move a value onto a tie.</summary>
    internal static byte EncodeE5M2(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint sign = (bits >> 24) & 0x80u;
        float mag = MathF.Abs(value);
        if (float.IsNaN(value)) return (byte)(sign | 0x7Eu);
        if (mag >= 61440f) return (byte)(sign | 0x7Cu);
        // Subnormals are multiples of 2^-16. A rounded 4 is the first normal.
        if (mag < 1f / 16384f) return (byte)(sign | (uint)MathF.Round(mag * 65536f));
        uint m = bits & 0x7FFFFFFFu;
        uint rounded = (m + 0xFFFFFu + ((m >> 21) & 1u)) >> 21;
        return (byte)(sign | (rounded - ((127u - 15u) << 2)));
    }

    /// <summary>Returns <paramref name="t"/> as F32, host-casting if needed. On the pass-through (already-F32) path the caller does not own the result.</summary>
    public static Tensor EnsureF32(Tensor t) => t.DType == DType.F32 ? t : t.CastTo(DType.F32);

    /// <summary><see cref="EnsureF32(Tensor)"/>, with a copy handed to <paramref name="owned"/> as soon as it exists. An F32 tensor stays borrowed.</summary>
    public static Tensor EnsureF32(Tensor t, ICollection<IDisposable> owned)
    {
        Tensor f32 = EnsureF32(t);
        if (!ReferenceEquals(f32, t)) owned.Add(f32);
        return f32;
    }

    /// <summary>The same weights in F32, with the copies handed to <paramref name="owned"/>.</summary>
    public static Dictionary<string, Tensor> EnsureF32(IReadOnlyDictionary<string, Tensor> weights, ICollection<IDisposable> owned)
    {
        Dictionary<string, Tensor> widened = new(weights.Count);
        foreach ((string key, Tensor weight) in weights) widened[key] = EnsureF32(weight, owned);
        return widened;
    }

    /// <summary>Looks up <paramref name="key"/> in <paramref name="weights"/> and returns it as F32 via <see cref="EnsureF32"/>. New code reads
    /// checkpoints through <see cref="CheckpointTensors"/>, which names a missing key, checks the shape, tracks the copy and refuses a quantized tensor.</summary>
    public static Tensor LoadF32(IReadOnlyDictionary<string, Tensor> weights, string key) => EnsureF32(weights[key]);

    /// <summary>As <see cref="LoadF32"/> but returns null when <paramref name="key"/> is absent, for optional weights.</summary>
    public static Tensor? LoadF32Opt(IReadOnlyDictionary<string, Tensor> weights, string key)
        => weights.TryGetValue(key, out Tensor? t) ? EnsureF32(t) : null;

    /// <summary>Truncating F32→BF16 bit pattern, matching <see cref="Tensor.CastTo"/> bit for bit (not round-to-nearest-even).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort F32ToBf16Bits(float value) => (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16);

    /// <summary>Returns a NEW owned F32 <c>[in, out]</c>→<c>[out, in]</c> relabel of an F32 rank-2 GGUF weight — the bytes are already row-major <c>[out, in]</c>, so only the shape changes, but the data is copied so the result never aliases the loader's mmap; contrast <c>GgufModelLoader.RelabelRank2ToPyTorchOrder</c>, which is a dtype-preserving metadata-only reshape returning borrowed views.</summary>
    public static unsafe Tensor RelabelRank2Copy(Tensor t)
    {
        Tensor outp = new(new TensorShape((int)t.Shape[1], (int)t.Shape[0]), DType.F32);
        Buffer.MemoryCopy((void*)t.DataPointer, (void*)outp.DataPointer, outp.ElementCount * 4, t.ElementCount * 4);
        return outp;
    }
}
