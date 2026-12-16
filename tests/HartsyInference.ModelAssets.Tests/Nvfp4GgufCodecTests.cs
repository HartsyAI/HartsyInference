using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The ggml NVFP4 block (type 40): bit-exact against ggml's <c>dequantize_row_nvfp4</c> over every scale byte and every nibble code.</summary>
public sealed class Nvfp4GgufCodecTests
{
    // Digests of tools/gguf/nvfp4_reference.py, a transcription of ggml-quants.c at llama.cpp 66a3b01b.
    private const string InputSha256 = "dcbb29de1f20d70bd570d2e263a84af140778c2ea91c66597dc109f394910bd9";
    private const string OutputSha256 = "743d02f94237361851f85621c216912039ca7109e0b000ff442f55946838dd47";

    private static byte[] CoveringBlocks()
    {
        byte[] raw = new byte[512 * Codec_NVFP4.BlockBytes];
        int block = 0;
        for (int scale = 0; scale < 256; scale++)
        {
            foreach (int variant in new[] { 0, 8 })
            {
                Span<byte> b = raw.AsSpan(block++ * Codec_NVFP4.BlockBytes, Codec_NVFP4.BlockBytes);
                b[..4].Fill((byte)scale);
                for (int s = 0; s < 4; s++)
                {
                    for (int j = 0; j < 8; j++)
                    {
                        b[4 + s * 8 + j] = (byte)(((j + s + variant) & 15) | (((j + 8 + 3 * s + variant) & 15) << 4));
                    }
                }
            }
        }
        return raw;
    }

    [Fact]
    public void DequantMatchesGgmlOverEveryScaleAndNibble()
    {
        byte[] raw = CoveringBlocks();
        Assert.Equal(InputSha256, Convert.ToHexString(SHA256.HashData(raw)).ToLowerInvariant());

        using Tensor packed = new(new TensorShape(512, Codec_NVFP4.BlockElems), DType.NVFP4);
        raw.CopyTo(packed.AsSpan<byte>());
        using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);

        Assert.Equal(OutputSha256, Convert.ToHexString(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(wide.AsReadOnlySpan<float>()))).ToLowerInvariant());
    }

    [Theory]
    [InlineData(0x00, 0f)]
    [InlineData(0x7F, 0f)]
    [InlineData(0x08, 0.5f * 0.015625f)]
    [InlineData(0x01, 0.5f * 1f / 512f)]
    [InlineData(0x38, 0.5f)]
    [InlineData(0x7E, 0.5f * 448f)]
    public void ScaleDecodeIsTheUnsignedE4M3Halved(byte code, float expected) => Assert.Equal(expected, Codec_NVFP4.Ue4m3ToF32(code));

    [Fact]
    public void TheSignBitOfAScaleIsIgnoredAsInGgml()
    {
        for (int x = 0; x < 128; x++)
        {
            if (x == 0x7F) continue;
            Assert.Equal(Codec_NVFP4.Ue4m3ToF32((byte)x), Codec_NVFP4.Ue4m3ToF32((byte)(x | 0x80)));
        }
    }

    [Fact]
    public void ABlockIs36BytesFor64Values()
    {
        Assert.Equal(36, DType.NVFP4.BlockByteSize);
        Assert.Equal(64, DType.NVFP4.BlockElementCount);
        Assert.Equal(40 * 36L, DType.NVFP4.ComputeByteCount(40 * 64));
    }

    [Fact]
    public void LowNibblesFillTheFirstHalfOfASubBlockAndHighNibblesTheSecond()
    {
        byte[] block = new byte[Codec_NVFP4.BlockBytes];
        block[0] = 0x38;   // scale 1.0 * 0.5 -> 0.5 per doubled codeword
        block[4] = 0x72;   // low nibble 2 (+1.0), high nibble 7 (+6.0)
        using Tensor packed = new(new TensorShape(1, Codec_NVFP4.BlockElems), DType.NVFP4);
        block.CopyTo(packed.AsSpan<byte>());
        using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);
        ReadOnlySpan<float> values = wide.AsReadOnlySpan<float>();
        Assert.Equal(1f, values[0]);
        Assert.Equal(6f, values[8]);
        Assert.Equal(0f, values[1]);
    }
}
