using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.Gguf.Codecs;

/// <summary>NVFP4 in ggml's layout: 64 values per 36-byte block, <c>[4 bytes UE4M3 scale, one per 16 values][32 bytes E2M1 nibbles]</c>. In each 16-value sub-block the low nibbles are
/// values 0 to 7 and the high nibbles values 8 to 15 (ggml <c>dequantize_row_nvfp4</c>). A value is <c>kvalues_fp4[nibble] * ue4m3(scale)</c>, with the codeword table doubled and
/// <see cref="Ue4m3ToF32"/> halved to compensate.</summary>
public sealed unsafe class Codec_NVFP4 : GgufCodecBase
{
    /// <summary>Values per block.</summary>
    public const int BlockElems = 64;

    /// <summary>Bytes per block.</summary>
    public const int BlockBytes = 36;

    /// <summary>Values sharing one scale.</summary>
    public const int SubBlockElems = 16;

    private const int SubBlocks = BlockElems / SubBlockElems;

    // ggml's kvalues_fp4: signed E2M1 codewords, doubled to keep the table integral.
    private static readonly sbyte[] Kvalues = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

    public override DType DType => DType.NVFP4;

    /// <summary>ggml <c>ggml_ue4m3_to_fp32</c>: an unsigned 4-bit exponent (bias 7), 3-bit mantissa scale, halved. Zero and 0x7F decode to zero, and the top bit is ignored.</summary>
    public static float Ue4m3ToF32(byte x)
    {
        if (x == 0 || x == 0x7F) return 0f;
        int exp = (x >> 3) & 0xF;
        int man = x & 0x7;
        float raw = exp == 0 ? MathF.ScaleB(man, -9) : MathF.ScaleB(1f + man / 8f, exp - 7);
        return raw * 0.5f;
    }

    public override void DequantizeToF32(byte* src, float* dst, long elementCount)
    {
        if (elementCount % BlockElems != 0)
            throw new ArgumentException($"NVFP4 needs a multiple of {BlockElems} values; got {elementCount}.", nameof(elementCount));
        long blocks = elementCount / BlockElems;
        for (long b = 0; b < blocks; b++)
        {
            byte* block = src + b * BlockBytes;
            byte* qs = block + SubBlocks;
            float* y = dst + b * BlockElems;
            for (int s = 0; s < SubBlocks; s++)
            {
                float d = Ue4m3ToF32(block[s]);
                float* yb = y + s * SubBlockElems;
                for (int j = 0; j < SubBlockElems / 2; j++)
                {
                    byte q = qs[s * (SubBlockElems / 2) + j];
                    yb[j] = Kvalues[q & 0x0F] * d;
                    yb[j + SubBlockElems / 2] = Kvalues[q >> 4] * d;
                }
            }
        }
    }
}
