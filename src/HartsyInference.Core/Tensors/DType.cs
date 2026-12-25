using System.Diagnostics;

using HartsyInference.Core.Exceptions;

namespace HartsyInference.Core.Tensors;

/// <summary>Describes a tensor element data type with inline metadata for quantized block formats.</summary>
public readonly record struct DType(string Name, int SizeInBytes, bool IsQuantized, int BlockByteSize = 0, int BlockElementCount = 1)
{
    /// <summary>32-bit IEEE 754 floating point.</summary>
    public static readonly DType F32 = new("F32", 4, false);

    /// <summary>16-bit IEEE 754 floating point (half precision).</summary>
    public static readonly DType F16 = new("F16", 2, false);

    /// <summary>16-bit Brain floating point (bfloat16).</summary>
    public static readonly DType BF16 = new("BF16", 2, false);

    /// <summary>8-bit floating point E4M3 (4-bit exponent, 3-bit mantissa, bias 7, no infinities; 0x7F/0xFF are NaN and ±448 is the largest finite value, as
    /// <c>torch.float8_e4m3fn</c>). Standard for FP8 inference weights.</summary>
    public static readonly DType F8E4M3 = new("F8_E4M3", 1, false);

    /// <summary>8-bit floating point E5M2 (5-bit exponent, 2-bit mantissa). Wider range, lower precision than E4M3.</summary>
    public static readonly DType F8E5M2 = new("F8_E5M2", 1, false);

    /// <summary>8-bit exponent-only OCP MX scale: value is <c>2^(byte - 127)</c>, 0xFF is NaN.</summary>
    public static readonly DType F8E8M0 = new("F8_E8M0", 1, false);

    /// <summary>8-bit E4M3 FNUZ (AMD encoding); parsed from headers, refused where a tensor is materialised.</summary>
    public static readonly DType F8E4M3Fnuz = new("F8_E4M3FNUZ", 1, false);

    /// <summary>8-bit E5M2 FNUZ; parsed from headers, refused where a tensor is materialised.</summary>
    public static readonly DType F8E5M2Fnuz = new("F8_E5M2FNUZ", 1, false);

    /// <summary>4-bit floating point E2M1 (1 sign, 2 exponent, 1 mantissa), packed 2 elements per byte with a separate block-scale tensor. The resident format for native tensor-core FP4 GEMM on Blackwell (cuBLASLt <c>CUDA_R_4F_E2M1</c>). Block byte size 1 covers 2 elements; scales are stored separately.</summary>
    public static readonly DType F4E2M1 = new("F4_E2M1", 0, true, 1, 2);

    // ── Legacy 32-block quants (ggml type IDs 2-9) ─────────────────────

    /// <summary>4-bit quantization, 32 values per block: 2 bytes FP16 scale + 16 bytes packed nibbles. Reconstruction: <c>x = scale * (q - 8)</c> where q ∈ [0..15].</summary>
    public static readonly DType Q4_0 = new("Q4_0", 0, true, 18, 32);

    /// <summary>4-bit quantization with min, 32 values per block: 2 bytes FP16 scale + 2 bytes FP16 min + 16 bytes packed nibbles. Reconstruction: <c>x = scale * q + min</c>.</summary>
    public static readonly DType Q4_1 = new("Q4_1", 0, true, 20, 32);

    /// <summary>5-bit quantization, 32 values per block: 2 bytes FP16 scale + 4 bytes high-bit packing + 16 bytes low-nibble packing. Reconstruction: <c>x = scale * (q - 16)</c> where q ∈ [0..31].</summary>
    public static readonly DType Q5_0 = new("Q5_0", 0, true, 22, 32);

    /// <summary>5-bit quantization with min, 32 values per block: 2 scale + 2 min + 4 high bits + 16 low nibbles.</summary>
    public static readonly DType Q5_1 = new("Q5_1", 0, true, 24, 32);

    /// <summary>8-bit block quantization (32 values per block, 1 FP16 scale).</summary>
    public static readonly DType Q8_0 = new("Q8_0", 0, true, 34, 32);

    /// <summary>8-bit block quantization with cached row sums (used as activation quant during inference). 32 values, 4 bytes scale + 4 bytes sum + 32 bytes int8.</summary>
    public static readonly DType Q8_1 = new("Q8_1", 0, true, 40, 32);

    // ── K-quants (ggml type IDs 10-15) ─────────────────────────────────

    /// <summary>2-bit K-quant. 256 values / 84 bytes super-block. Mixed 2-bit and 4-bit packing.</summary>
    public static readonly DType Q2_K = new("Q2_K", 0, true, 84, 256);

    /// <summary>3-bit K-quant. 256 values / 110 bytes super-block.</summary>
    public static readonly DType Q3_K = new("Q3_K", 0, true, 110, 256);

    /// <summary>4-bit K-quant. 256 values / 144 bytes super-block. 6-bit scales/mins per sub-block.</summary>
    public static readonly DType Q4_K = new("Q4_K", 0, true, 144, 256);

    /// <summary>5-bit K-quant. 256 values / 176 bytes super-block (144 like Q4_K + 32 bytes high bits).</summary>
    public static readonly DType Q5_K = new("Q5_K", 0, true, 176, 256);

    /// <summary>6-bit K-quant. 256 values / 210 bytes super-block. Highest-quality k-quant.</summary>
    public static readonly DType Q6_K = new("Q6_K", 0, true, 210, 256);

    /// <summary>8-bit K-quant. 256 values / 292 bytes. Used as an intermediate in mixed-quant matmul, rare for stored weights.</summary>
    public static readonly DType Q8_K = new("Q8_K", 0, true, 292, 256);

    // ── i-quants (ggml type IDs 16-29) — importance-weighted with lookup tables ─────────────

    /// <summary>i-quant 2-bit XXS. 256 values / 66 bytes. Uses lookup tables.</summary>
    public static readonly DType IQ2_XXS = new("IQ2_XXS", 0, true, 66, 256);

    /// <summary>i-quant 2-bit XS. 256 values / 74 bytes.</summary>
    public static readonly DType IQ2_XS = new("IQ2_XS", 0, true, 74, 256);

    /// <summary>i-quant 3-bit XXS. 256 values / 98 bytes.</summary>
    public static readonly DType IQ3_XXS = new("IQ3_XXS", 0, true, 98, 256);

    /// <summary>i-quant 1-bit S. 256 values / 50 bytes.</summary>
    public static readonly DType IQ1_S = new("IQ1_S", 0, true, 50, 256);

    /// <summary>i-quant 4-bit non-linear. 32 values / 18 bytes per block (block-32 layout, lookup table for codepoints).</summary>
    public static readonly DType IQ4_NL = new("IQ4_NL", 0, true, 18, 32);

    /// <summary>i-quant 3-bit S. 256 values / 110 bytes.</summary>
    public static readonly DType IQ3_S = new("IQ3_S", 0, true, 110, 256);

    /// <summary>i-quant 2-bit S. 256 values / 82 bytes.</summary>
    public static readonly DType IQ2_S = new("IQ2_S", 0, true, 82, 256);

    /// <summary>i-quant 4-bit XS. 256 values / 136 bytes (super-block layout).</summary>
    public static readonly DType IQ4_XS = new("IQ4_XS", 0, true, 136, 256);

    /// <summary>i-quant 1-bit M. 256 values / 56 bytes.</summary>
    public static readonly DType IQ1_M = new("IQ1_M", 0, true, 56, 256);

    // ── Ternary (ggml type IDs 34-35) ──────────────────────────────────

    /// <summary>Ternary 1.6875-bit. 256 values / 54 bytes.</summary>
    public static readonly DType TQ1_0 = new("TQ1_0", 0, true, 54, 256);

    /// <summary>Ternary 2.0625-bit. 256 values / 66 bytes.</summary>
    public static readonly DType TQ2_0 = new("TQ2_0", 0, true, 66, 256);

    /// <summary>OCP MX microscaling 4-bit (E2M1 codewords + shared E8M0 block scale, ggml type id 39). 32 values / 17 bytes per block: 1-byte power-of-two scale + 16 bytes of packed 4-bit codewords.</summary>
    public static readonly DType MXFP4 = new("MXFP4", 0, true, 17, 32);

    /// <summary>NVIDIA NVFP4 in ggml's block layout (ggml type id 40). 64 values / 36 bytes: four UE4M3 scales (one per 16 values) then 32 bytes of packed E2M1 nibbles.
    /// Not the ModelOpt layout (<see cref="QuantEncoding.Nvfp4"/>), whose scales live in a separate tensor.</summary>
    public static readonly DType NVFP4 = new("NVFP4", 0, true, 36, 64);

    // ── Scalar-grid block quants (ggml type IDs 41-42) ─────────────────

    /// <summary>1-bit block quantization (ggml type id 41), 128 values per block: 2 bytes fp16 scale + 16 bytes of sign bits
    /// (18 bytes, 1.125 bits per weight). Value = <c>bit ? scale : -scale</c>.</summary>
    public static readonly DType Q1_0 = new("Q1_0", 0, true, 18, 128);

    /// <summary>2-bit block quantization (ggml type id 42, also the expert-pack format), 64 values per block: 2 bytes fp16 scale +
    /// 16 bytes of 2-bit codes (18 bytes, 2.25 bits per weight). Value = <c>grid[code] * scale</c> with grid <c>{-1, 0, 1, 2}</c>.</summary>
    public static readonly DType Q2_0 = new("Q2_0", 0, true, 18, 64);

    /// <summary>Signed 8-bit integer.</summary>
    public static readonly DType I8 = new("I8", 1, false);

    /// <summary>Unsigned 8-bit integer.</summary>
    public static readonly DType U8 = new("U8", 1, false);

    /// <summary>Unsigned 16-bit integer.</summary>
    public static readonly DType U16 = new("U16", 2, false);

    /// <summary>Unsigned 32-bit integer; MLX stores packed 4-bit affine weights in it.</summary>
    public static readonly DType U32 = new("U32", 4, false);

    /// <summary>Unsigned 64-bit integer.</summary>
    public static readonly DType U64 = new("U64", 8, false);

    /// <summary>Signed 16-bit integer; EXL3 stores its trellis bitstream in it (the bytes are an opaque bit-packed stream, not numbers).</summary>
    public static readonly DType I16 = new("I16", 2, false);

    /// <summary>Signed 32-bit integer.</summary>
    public static readonly DType I32 = new("I32", 4, false);

    /// <summary>Signed 64-bit integer.</summary>
    public static readonly DType I64 = new("I64", 8, false);

    /// <summary>Boolean (1 byte per element).</summary>
    public static readonly DType Bool = new("BOOL", 1, false);

    /// <summary>64-bit IEEE 754 floating point (double precision).</summary>
    public static readonly DType F64 = new("F64", 8, false);

    /// <summary>64-bit complex (two F32 parts); parsed from headers so a file holding a buffer of it opens, refused where a tensor is materialised.</summary>
    public static readonly DType C64 = new("C64", 8, false);

    /// <summary>Whether this dtype is a floating-point format (F32, F16, BF16, F8E4M3, F8E5M2).</summary>
    public bool IsFloatingPoint => this == F32 || this == F16 || this == BF16 || this == F8E4M3 || this == F8E5M2;

    /// <summary>Whether this dtype is an FP8 format.</summary>
    public bool IsFp8 => this == F8E4M3 || this == F8E5M2;

    /// <summary>Whether this is an FNUZ FP8 encoding that no engine kernel decodes.</summary>
    public bool IsFnuz => this == F8E4M3Fnuz || this == F8E5M2Fnuz;

    /// <summary>Whether this is a complex format that no engine kernel reads.</summary>
    public bool IsComplex => this == C64;

    /// <summary>Whether this dtype is the FP4 (e2m1) tensor-core format.</summary>
    public bool IsFp4 => this == F4E2M1;

    /// <summary>Computes total byte count for a given element count. Asserts block alignment for quantized types.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long ComputeByteCount(long elementCount)
    {
        if (IsQuantized)
        {
            // Throws rather than asserts: a Debug.Assert is compiled out of Release, and the integer division
            // below then silently returns a buffer one block too small for what a codec is about to write. That
            // is a heap overrun in the build people actually run, and it surfaces far away as an allocator abort.
            if (elementCount % BlockElementCount != 0)
            {
                throw new HartsyInferenceException(
                    $"{Name} stores {BlockElementCount} elements per block, so a {elementCount}-element tensor "
                    + $"does not fit a whole number of them ({elementCount % BlockElementCount} left over). "
                    + "Keep this tensor at F16, or pad it to a block boundary before quantizing.");
            }
            return (elementCount / BlockElementCount) * BlockByteSize;
        }

        return elementCount * SizeInBytes;
    }

    /// <summary>Returns the Name for diagnostic display.</summary>
    public override string ToString() => Name;
}
