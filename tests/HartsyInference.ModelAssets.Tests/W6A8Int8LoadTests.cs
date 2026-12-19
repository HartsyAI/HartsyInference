using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>ComfyUI's <c>w6a8_int8</c> format (the Comfy-Org MiniMax-H3 w6a8 DiT: group 32, ConvRot 256) decodes at load to the
/// <c>int8_tensorwise</c> grid the format multiplies on, and a header shows each such weight at its logical shape. The packing
/// mirrors comfy-kitchen <c>tensor/w4a8_packed.py</c> <c>_pack_codes</c> @ab8e3cb365: a K/2-byte nibble plane, then a K/4-byte
/// plane of each code's top two bits; codes are <c>q + 32</c> in 1..63.</summary>
public sealed class W6A8Int8LoadTests
{
    private const int Rows = 4, K = 512, Group = 32, Rotation = 256;
    private const string Descriptor = "{\"format\": \"w6a8_int8\", \"group_size\": 32, \"convrot\": true, \"convrot_groupsize\": 256}";

    [Fact]
    public void W6A8LayerDecodesToTheInt8TensorwiseGridWithItsRowScaleAndRotation()
    {
        Dictionary<string, Tensor> source = Layer("blk.fc", Descriptor, K * 3 / 4);
        List<Tensor> owned = [];
        try
        {
            Dictionary<string, Tensor> decoded = CheckpointConvertUtils.DequantW4A8(source, owned);

            Assert.Equal(["blk.fc.weight"], decoded.Keys);
            Tensor grid = decoded["blk.fc.weight"];
            Assert.Equal(DType.I8, grid.DType);
            Assert.Equal(new TensorShape(Rows, K), grid.Shape);
            QuantWeightInfo info = grid.QuantInfo!;
            Assert.Equal("int8_tensorwise", info.Format);
            Assert.Equal(Rotation, info.ConvRotGroupSize);
            Assert.Same(source["blk.fc.weight_s_channel"], info.RowScale);
            ReadOnlySpan<sbyte> q = grid.AsReadOnlySpan<sbyte>();
            for (int r = 0; r < Rows; r++)
                for (int c = 0; c < K; c++)
                    Assert.Equal(Expected(r, c), q[r * K + c]);
        }
        finally
        {
            foreach (Tensor t in owned) t.Dispose();
            foreach (Tensor t in source.Values) t.Dispose();
        }
    }

    [Fact]
    public void W6A8DescriptorOverAFourBitWidthRefuses()
    {
        // K/2 bytes per row with s_rel at group 32 is a 4-bit layout; the format name fixes 6 bits.
        Dictionary<string, Tensor> source = Layer("blk.fc", Descriptor, K / 2);
        try
        {
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => CheckpointConvertUtils.DequantW4A8(source));
            Assert.Contains("6-bit", error.Message, StringComparison.Ordinal);
        }
        finally
        {
            foreach (Tensor t in source.Values) t.Dispose();
        }
    }

    [Fact]
    public void HeaderViewShowsTheLogicalShapeAndLeavesOtherWeightsAlone()
    {
        Dictionary<string, Tensor> source = Layer("blk.fc", Descriptor, K * 3 / 4);
        source["blk.other.weight"] = new Tensor(new TensorShape(Rows, K), DType.I8);
        string path = Path.Combine(Path.GetTempPath(), $"w6a8-view-{Guid.NewGuid():N}.safetensors");
        try
        {
            SafeTensorsWriter.Save(path, source);
            CheckpointHeader header = CheckpointHeader.Read(path);
            GroupedInt8Header read = GroupedInt8HeaderView.Apply(path, header);
            IReadOnlyDictionary<string, SafeTensorDescriptor> view = read.Descriptors;
            Assert.Equal(["blk.fc.weight"], read.DecodedWeights);

            Assert.Equal(new TensorShape(Rows, K * 3 / 4), header.Descriptors["blk.fc.weight"].Shape);
            SafeTensorDescriptor logical = view["blk.fc.weight"];
            Assert.Equal(DType.I8, logical.DType);
            Assert.Equal(new TensorShape(Rows, K), logical.Shape);
            Assert.Equal((long)Rows * K, logical.ByteLength);
            Assert.Same(header.Descriptors["blk.other.weight"], view["blk.other.weight"]);
            Assert.Same(header.Descriptors["blk.fc.weight_s_rel"], view["blk.fc.weight_s_rel"]);
        }
        finally
        {
            File.Delete(path);
            foreach (Tensor t in source.Values) t.Dispose();
        }
    }

    [Fact]
    public void CorrectedFourBitHeaderMatchesTheLoadedBf16Weight()
    {
        const string descriptor = "{\"format\":\"asym_w4a8_int8\",\"group_size\":32}";
        Dictionary<string, Tensor> source = Layer("blk.fc", descriptor, K / 2);
        source["blk.fc.weight_correction"] = new Tensor(new TensorShape(K / Group, Rows), DType.F32);
        string path = Path.Combine(Path.GetTempPath(), $"w4a8-view-{Guid.NewGuid():N}.safetensors");
        List<Tensor> owned = [];
        try
        {
            SafeTensorsWriter.Save(path, source);
            GroupedInt8Header header = GroupedInt8HeaderView.Apply(path, CheckpointHeader.Read(path));
            Dictionary<string, Tensor> loaded = CheckpointConvertUtils.DequantW4A8(source, owned);
            Assert.Equal(DType.BF16, loaded["blk.fc.weight"].DType);
            Assert.Equal(loaded["blk.fc.weight"].DType, header.Descriptors["blk.fc.weight"].DType);
            Assert.Equal((long)Rows * K * 2, header.Descriptors["blk.fc.weight"].ByteLength);
        }
        finally
        {
            File.Delete(path);
            foreach (Tensor t in owned) t.Dispose();
            foreach (Tensor t in source.Values) t.Dispose();
        }
    }

    [Fact]
    public void HeaderViewRefusesAW6A8LayerWithoutItsChannelScale()
    {
        Dictionary<string, SafeTensorDescriptor> descriptors = new(StringComparer.Ordinal)
        {
            ["blk.fc.weight"] = Describe("blk.fc.weight", DType.I8, Rows, K * 3 / 4),
            ["blk.fc.weight_s_rel"] = Describe("blk.fc.weight_s_rel", DType.F8E4M3, Rows, K / Group),
            ["blk.fc.comfy_quant"] = Describe("blk.fc.comfy_quant", DType.U8, Descriptor.Length),
        };
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() =>
            GroupedInt8HeaderView.Apply(descriptors, _ => Encoding.UTF8.GetBytes(Descriptor), "test"));
        Assert.Contains("weight_s_channel", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("F16")]
    [InlineData("BF16")]
    public void HeaderViewExpandsExpertStacksAndAcceptsFloatScales(string scaleType)
    {
        DType scaleDtype = scaleType == "F16" ? DType.F16 : DType.BF16;
        const string descriptor = "{\"format\":\"asym_w4a8_int8\",\"group_size\":32}";
        Dictionary<string, SafeTensorDescriptor> descriptors = new(StringComparer.Ordinal)
        {
            ["experts.weight"] = Describe("experts.weight", DType.I8, 3, Rows, K / 2),
            ["experts.weight_s_rel"] = Describe("experts.weight_s_rel", scaleDtype, 3, Rows, K / Group),
            ["experts.weight_s_channel"] = Describe("experts.weight_s_channel", DType.F32, 3, Rows),
            ["experts.comfy_quant"] = Describe("experts.comfy_quant", DType.U8, descriptor.Length),
        };
        GroupedInt8Header result = GroupedInt8HeaderView.Apply(descriptors, _ => Encoding.UTF8.GetBytes(descriptor), "test");
        SafeTensorDescriptor weight = result.Descriptors["experts.weight"];
        Assert.Equal(new TensorShape(3, Rows, K), weight.Shape);
        Assert.Equal(3L * Rows * K, weight.ByteLength);
        Assert.Contains("experts.weight", result.DecodedWeights);
        descriptors["experts.weight_s_rel"] = Describe("experts.weight_s_rel", scaleDtype, Rows, 3, K / Group);
        Assert.Throws<HartsyInferenceException>(() =>
            GroupedInt8HeaderView.Apply(descriptors, _ => Encoding.UTF8.GetBytes(descriptor), "test"));
    }

    [Fact]
    public void HeaderWithoutGroupedScalesComesBackUnchanged()
    {
        Dictionary<string, SafeTensorDescriptor> descriptors = new(StringComparer.Ordinal)
        {
            ["blk.fc.weight"] = Describe("blk.fc.weight", DType.I8, Rows, K),
        };
        GroupedInt8Header read = GroupedInt8HeaderView.Apply(descriptors, _ => throw new InvalidOperationException("no read"), "test");
        Assert.Same(descriptors, read.Descriptors);
        Assert.Empty(read.DecodedWeights);
    }

    /// <summary>A 6-bit code per cell, covering 1..63 across the tensor.</summary>
    private static int Code(int r, int c) => 1 + (r * 131 + c * 7) % 63;

    /// <summary>The per-group relative scale; small steps make rounding and clamping both happen.</summary>
    private static float RelScale(int r, int g) => 0.75f + 0.5f * ((r + g) % 7);

    /// <summary>comfy-kitchen <c>_dequant_int4_grouped_to_int8</c>: <c>clamp(round((code − 32)·s_rel), −127, 127)</c>, half to even.</summary>
    private static sbyte Expected(int r, int c) =>
        (sbyte)Math.Clamp(MathF.Round((Code(r, c) - 32) * RelScale(r, c / Group), MidpointRounding.ToEven), -127f, 127f);

    /// <summary>One grouped layer as the file stores it; <paramref name="width"/> bytes per packed row.</summary>
    private static Dictionary<string, Tensor> Layer(string stem, string descriptor, int width)
    {
        Tensor packed = new(new TensorShape(Rows, width), DType.I8);
        Span<byte> bytes = packed.AsSpan<byte>();
        bytes.Clear();
        for (int r = 0; r < Rows; r++)
        {
            Span<byte> row = bytes.Slice(r * width, width);
            for (int c = 0; c < K && c / 2 < width; c++)
                row[c / 2] |= (byte)((Code(r, c) & 0xF) << (4 * (c & 1)));
            for (int c = 0; c < K && K / 2 + c / 4 < width; c++)
                row[K / 2 + c / 4] |= (byte)(((Code(r, c) >> 4) & 0x3) << (2 * (c & 3)));
        }
        Tensor sRel = new(new TensorShape(Rows, K / Group), DType.F32);
        Span<float> rel = sRel.AsSpan<float>();
        for (int r = 0; r < Rows; r++)
            for (int g = 0; g < K / Group; g++)
                rel[r * (K / Group) + g] = RelScale(r, g);
        Tensor sChannel = new(new TensorShape(Rows), DType.F32);
        sChannel.AsSpan<float>().Fill(0.01f);
        byte[] json = Encoding.UTF8.GetBytes(descriptor);
        Tensor blob = new(new TensorShape(json.Length), DType.U8);
        json.CopyTo(blob.AsSpan<byte>());
        return new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            [stem + ".weight"] = packed,
            [stem + ".weight_s_rel"] = sRel,
            [stem + ".weight_s_channel"] = sChannel,
            [stem + ".comfy_quant"] = blob,
        };
    }

    private static SafeTensorDescriptor Describe(string name, DType dtype, params long[] shape) => new()
    {
        Name = name,
        DType = dtype,
        Shape = new TensorShape(shape),
        DataOffset = 0,
        ByteLength = new TensorShape(shape).ElementCount * (dtype == DType.F32 ? 4 : 1),
    };
}
