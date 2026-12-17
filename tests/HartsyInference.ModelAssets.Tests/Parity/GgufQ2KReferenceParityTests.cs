using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Parity;

/// <summary>The Q2_K decode against gguf-py 0.17.1's <c>gguf.quants.dequantize</c>, a decoder outside this codebase.</summary>
public sealed class GgufQ2KReferenceParityTests
{
    /// <summary>Seven blocks: the first two of <c>blocks.0.attn.out_proj.weight</c> in unsloth's
    /// <c>minimax_h3_fl2va_pruned-Q2_K.gguf</c> (sha256 <c>696866a3…</c>), then five random blocks whose scales are zero, an F16
    /// subnormal, 60000, a negative subnormal min and a -60000 min.</summary>
    private const string Blocks =
        "dfad5beeff79cdaf9967aa89aa38675aa625679ee1a19395aa6675b8e0ea01f376e78c367c0663929de17545e96d5a6ca65aae7e955ba8e4" +
        "4e6ab7a821d9675d958482bf1ba87c57ce9a1d455a1f859b89207e244455464524344475458cfffdbe897add5466ff3655958b9785436035" +
        "c78a5a60405de6a490d185168357a5f351c9d5895b81a3a1781aa98aed2758992521556618e051dcea911f95781eaec54594b658681ee020" +
        "babbb6faf3fe08fa81ace9fcf7815461b43cde2b7cdd59ec8e3eda1a5246fe42841e87234658b051fa763a891f3a3b1e8751bdcb5265e43d" +
        "9bf23ac986708b51dc4b22cbbce5cdf6fb0e55f5b68d7e430000979df7c6e570023835414d7e209c5d46a8e5084916dd74a85ea503391fdd" +
        "cd59ba849105c5acad3280f47786eda87027190cd49d5abcf2a919bd3c6206394868f9dd8b870c2ca566e9c90084d3de3e969b7b01002da1" +
        "cbaf8e29813c06af17eaa30a3c41d6ab24acc523a6ac6b9ce51e7a8caf28650f6d51b12d4d164ffa660e476741225f7064b00a74b7255888" +
        "5c9b6b311047cd005dd64ea5800a53401c635ba88007c6db537b4a1c4d5ae06c7ba40d2d33a25ebc1422ebb235060becc997a5c651154a27" +
        "ee13b1cd6bb304feb38d8d5bb44bad2e301d19da393dabf0abcb92f9c8f73d16a3cf03e14ca8dc775e30886edea238d4333dbde77b840180" +
        "a34596c201c87cde90b386ddc56ff6f905875d54d78b7ad7b016dd6c5961e972844be6c1f4a3d95eabe6d2c06639907b12d70f02b9359917" +
        "c8e186c36ae7073a9ff213fca6675c8992babb2bca11b5bb619c53fb";

    /// <summary>SHA-256 of gguf-py's little-endian F32 decode of <see cref="Blocks"/>.</summary>
    private const string ReferenceSha256 = "1e65bcd3d38540b5b586692fdce0bf7ae8ca4dba7227e1606031b64a05cc6f05";

    [Fact]
    public void TheF32DecodeEqualsGgufPyBitForBit()
    {
        byte[] bytes = Convert.FromHexString(Blocks);
        Assert.Equal(7 * DType.Q2_K.BlockByteSize, bytes.Length);
        using Tensor packed = new(new TensorShape(7, DType.Q2_K.BlockElementCount), DType.Q2_K);
        bytes.CopyTo(packed.AsSpan<byte>());

        using Tensor decoded = GgufDequantizer.Dequantize(packed, DType.F32);

        ReadOnlySpan<float> values = decoded.AsReadOnlySpan<float>();
        // Spot values from the reference, so a failure shows where the decode went wrong before the hash does.
        Assert.Equal(0.0376129150390625f, values[0]);
        Assert.Equal(-0.09525299072265625f, values[1]);
        Assert.Equal(0.17047882080078125f, values[2]);
        Assert.Equal(0.14152556657791138f, values[1023]);
        string hash = Convert.ToHexString(SHA256.HashData(decoded.AsReadOnlySpan<byte>())).ToLowerInvariant();
        Assert.Equal(ReferenceSha256, hash);
    }

    /// <summary>Every <c>.q2k</c> file that <c>tests/python-reference/dump_gguf_q2k_reference.py</c> wrote to
    /// <c>GGUF_Q2K_REF_DIR</c> decodes to its <c>.ref.f32</c> bit for bit, in F32 and as BF16 rounded to nearest even.</summary>
    [Q2KReferenceDumpFact]
    [Trait("Category", "Integration")]
    public void TheDumpedWeightsDecodeAsGgufPyDecodesThem()
    {
        string folder = Environment.GetEnvironmentVariable(Q2KReferenceDumpFactAttribute.Variable)!;
        string[] files = Directory.GetFiles(folder, "*.q2k");
        Assert.NotEmpty(files);
        foreach (string file in files)
        {
            byte[] bytes = File.ReadAllBytes(file);
            float[] reference = new float[bytes.Length / DType.Q2_K.BlockByteSize * DType.Q2_K.BlockElementCount];
            byte[] referenceBytes = File.ReadAllBytes(Path.ChangeExtension(file, ".ref.f32"));
            Assert.Equal(reference.Length * sizeof(float), referenceBytes.Length);
            Buffer.BlockCopy(referenceBytes, 0, reference, 0, referenceBytes.Length);
            using Tensor packed = new(new TensorShape(reference.Length), DType.Q2_K);
            bytes.CopyTo(packed.AsSpan<byte>());

            using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);
            using Tensor narrow = GgufDequantizer.Dequantize(packed, DType.BF16);

            ReadOnlySpan<float> values = wide.AsReadOnlySpan<float>();
            ReadOnlySpan<ushort> bits = narrow.AsReadOnlySpan<ushort>();
            for (int i = 0; i < reference.Length; i++)
            {
                uint expected = BitConverter.SingleToUInt32Bits(reference[i]);
                if (BitConverter.SingleToUInt32Bits(values[i]) != expected)
                    Assert.Fail($"{Path.GetFileName(file)}[{i}]: {values[i]} against gguf-py {reference[i]}");
                ushort expectedBf16 = (ushort)((expected + 0x7FFF + ((expected >> 16) & 1)) >> 16);
                if (bits[i] != expectedBf16)
                    Assert.Fail($"{Path.GetFileName(file)}[{i}]: BF16 {bits[i]:X4} against {expectedBf16:X4}");
            }
        }
    }
}

/// <summary>Runs only when <c>GGUF_Q2K_REF_DIR</c> names a folder the gguf-py dump script wrote, and says so when it does not.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
internal sealed class Q2KReferenceDumpFactAttribute : FactAttribute
{
    public const string Variable = "GGUF_Q2K_REF_DIR";

    public Q2KReferenceDumpFactAttribute()
    {
        string? folder = Environment.GetEnvironmentVariable(Variable);
        if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
            Skip = $"SKIPPED: {Variable} names no gguf-py dump folder; the real-weight comparison did not run.";
    }
}
