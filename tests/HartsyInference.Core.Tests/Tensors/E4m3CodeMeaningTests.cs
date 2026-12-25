using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

/// <summary>The e4m3 code 0x7F means one thing on the host: NaN, as <c>torch.float8_e4m3fn</c> and the OCP spec define it, with ±448 the
/// largest finite value. <see cref="Tensor.CastTo"/> and the NVFP4 scale table once read it as 480 while <see cref="LatentCodec"/>
/// read NaN. Every encoder saturates a finite or infinite overflow to ±448 and gives the NaN code only for NaN.</summary>
public sealed class E4m3CodeMeaningTests
{
    private static Tensor AllCodes()
    {
        Tensor codes = new(new TensorShape(256), DType.F8E4M3);
        Span<byte> bytes = codes.AsSpan<byte>();
        for (int i = 0; i < 256; i++) bytes[i] = (byte)i;
        return codes;
    }

    private static void AssertCode(int code, float actual, string what)
    {
        float expected = E4m3FnTorchTable.Values[code];
        if (float.IsNaN(expected))
            Assert.True(float.IsNaN(actual), $"{what}: code 0x{code:X2} decodes to {actual}, torch.float8_e4m3fn says NaN");
        else
            Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual),
                $"{what}: code 0x{code:X2} decodes to {actual}, torch.float8_e4m3fn says {expected}");
    }

    [Fact]
    public void EveryHostDecoderReadsEveryCodeAsTorchDoes()
    {
        using Tensor codes = AllCodes();
        using Tensor f32 = codes.CastTo(DType.F32);
        using Tensor f16 = codes.CastTo(DType.F16);
        using Tensor bf16 = codes.CastTo(DType.BF16);
        using Tensor dequantF16 = codes.DequantFp8E4M3ScaledToF16(1f);
        ReadOnlySpan<float> f32Values = f32.AsReadOnlySpan<float>();
        ReadOnlySpan<Half> f16Values = f16.AsReadOnlySpan<Half>();
        ReadOnlySpan<ushort> bf16Values = bf16.AsReadOnlySpan<ushort>();
        ReadOnlySpan<Half> dequantValues = dequantF16.AsReadOnlySpan<Half>();
        for (int code = 0; code < 256; code++)
        {
            AssertCode(code, LatentCodec.DecodeE4M3((byte)code), "LatentCodec.DecodeE4M3");
            AssertCode(code, Nvfp4ResidentCodec.E4M3Decode[code], "Nvfp4ResidentCodec.E4M3Decode");
            AssertCode(code, f32Values[code], "CastTo(F32)");
            AssertCode(code, (float)f16Values[code], "CastTo(F16)");
            AssertCode(code, BitConverter.Int32BitsToSingle(bf16Values[code] << 16), "CastTo(BF16)");
            AssertCode(code, (float)dequantValues[code], "DequantFp8E4M3ScaledToF16");
        }
    }

    /// <summary>Every finite code survives decode then encode unchanged through both host encoders.</summary>
    [Fact]
    public void EveryFiniteCodeRoundTripsThroughBothEncoders()
    {
        using Tensor values = new(new TensorShape(256), DType.F32);
        Span<float> span = values.AsSpan<float>();
        for (int code = 0; code < 256; code++) span[code] = LatentCodec.DecodeE4M3((byte)code);
        using Tensor encoded = values.CastTo(DType.F8E4M3);
        ReadOnlySpan<byte> tensorCodes = encoded.AsReadOnlySpan<byte>();
        for (int code = 0; code < 256; code++)
        {
            if ((code & 0x7F) == 0x7F) continue;
            Assert.Equal(code, tensorCodes[code]);
            Assert.Equal(code, LatentCodec.EncodeE4M3(span[code]));
        }
    }

    /// <summary>Past the largest finite value both encoders saturate (<c>cvt.rn.satfinite</c>). torch's
    /// unsaturated cast gives NaN above 464, so the two agree up to 464 and differ only where torch already gives NaN.</summary>
    [Theory]
    [InlineData(447f, 0x7E)]
    [InlineData(448f, 0x7E)]
    [InlineData(449f, 0x7E)]
    [InlineData(464f, 0x7E)]
    [InlineData(464.1f, 0x7E)]
    [InlineData(480f, 0x7E)]
    [InlineData(1000f, 0x7E)]
    [InlineData(float.PositiveInfinity, 0x7E)]
    [InlineData(-500f, 0xFE)]
    [InlineData(float.NegativeInfinity, 0xFE)]
    public void OverflowSaturatesToTheLargestFiniteCode(float value, int expected) => AssertBothEncoders(value, expected);

    /// <summary>NaN keeps its sign bit: a positive NaN is 0x7F, a negative one (<see cref="float.NaN"/> in .NET) 0xFF.</summary>
    [Fact]
    public void OnlyNaNEncodesAsTheNaNCode()
    {
        AssertBothEncoders(BitConverter.Int32BitsToSingle(0x7FC00000), 0x7F);
        AssertBothEncoders(BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00000)), 0xFF);
    }

    private static void AssertBothEncoders(float value, int expected)
    {
        Assert.Equal(expected, LatentCodec.EncodeE4M3(value));
        using Tensor f32 = new(new TensorShape(1), DType.F32);
        f32.AsSpan<float>()[0] = value;
        using Tensor fp8 = f32.CastTo(DType.F8E4M3);
        Assert.Equal(expected, fp8.AsReadOnlySpan<byte>()[0]);
    }

    /// <summary>An NVFP4 latent group whose amax/6 exceeds 464 once encoded its e4m3 scale as NaN and decoded every value to NaN; it now
    /// saturates the scale to 448 and the values stay finite.</summary>
    [Fact]
    public void ALatentFp4GroupPastTheScaleRangeStaysFinite()
    {
        float[] group = new float[16];
        for (int i = 0; i < group.Length; i++) group[i] = (i - 8) * 400f;
        byte[] codes = new byte[16];
        float scale = LatentCodec.QuantizeGroup(LatentEncoding.Fp4E2M1E4M3x16, group, codes, out byte scaleByte);
        Assert.Equal(0x7E, scaleByte);
        Assert.Equal(448f, scale);
    }
}
