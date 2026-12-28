using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class Dinov2HubInventoryTests
{
    [Fact]
    public void FusedHubLayoutMatchesStandaloneEncoderWithoutAllocatingOrSlicingTensors()
    {
        (Dictionary<string, TensorShape> hub, Dictionary<string, TensorShape> encoder) =
            Dinov2HubKeys.Layout(Dinov2Preset.LargeReg);
        Dictionary<string, TensorShape> expected = Dinov2InventoryTests.Shapes(Dinov2Preset.LargeReg);
        Assert.Equal(expected.OrderBy(pair => pair.Key), encoder.OrderBy(pair => pair.Key));
        Assert.Equal(new TensorShape(3072, 1024), hub["blocks.23.attn.qkv.weight"]);
        Assert.Equal(new TensorShape(3072), hub["blocks.23.attn.qkv.bias"]);

        Dictionary<string, SafeTensorDescriptor> header = Header();
        long mapped = Dinov2HubInventory.Validate(header);
        Assert.Equal(1_217_486_848L, mapped);
        Assert.Equal(expected.Values.Sum(shape => Tensor.ComputeByteSize(shape, DType.F32)), mapped);
        header.Add("mask_token", Descriptor("mask_token", new(1, 1024)));
        Assert.Equal(1_217_490_944L, header.Values.Sum(t => t.ByteLength));
        Assert.Equal(mapped, Dinov2HubInventory.Validate(header));
    }

    [Theory]
    [InlineData("register_tokens")]
    [InlineData("blocks.23.ls2.gamma")]
    [InlineData("blocks.0.attn.qkv.bias")]
    [InlineData("norm.weight")]
    public void RejectsMissingRequiredWeights(string key)
    {
        Dictionary<string, SafeTensorDescriptor> header = Header();
        Assert.True(header.Remove(key));
        Assert.Contains(key, Assert.Throws<InvalidDataException>(() => Dinov2HubInventory.Validate(header)).Message);
    }

    [Theory]
    [InlineData("blocks.24.norm1.weight")]
    [InlineData("blocks.1.attn.q_norm.weight")]
    [InlineData("blocks.0.attn.qkv.weight_scale")]
    [InlineData("encoder.layer.0.attention.attention.key.weight")]
    [InlineData("embeddings.mask_token")]
    public void RejectsUnsupportedVariantsAndSidecars(string key)
    {
        Dictionary<string, SafeTensorDescriptor> header = Header();
        header.Add(key, Descriptor(key, new(64)));
        Assert.Contains(key, Assert.Throws<NotSupportedException>(() => Dinov2HubInventory.Validate(header)).Message);
    }

    [Fact]
    public void RequiresCompleteF32FusedProjectionInRowOrder()
    {
        const string key = "blocks.5.attn.qkv.weight";
        Dictionary<string, SafeTensorDescriptor> header = Header();
        TensorShape shape = header[key].Shape;
        header[key] = Descriptor(key, shape, DType.F16);
        Assert.Throws<NotSupportedException>(() => Dinov2HubInventory.Validate(header));
        header[key] = Descriptor(key, new(1024, 3072));
        Assert.Throws<InvalidDataException>(() => Dinov2HubInventory.Validate(header));
        header[key] = Descriptor(key, shape, bytes: header[key].ByteLength - 4);
        Assert.Throws<InvalidDataException>(() => Dinov2HubInventory.Validate(header));
    }

    internal static Dictionary<string, SafeTensorDescriptor> Header() =>
        Dinov2HubKeys.Layout(Dinov2Preset.LargeReg).Hub.ToDictionary(
            pair => pair.Key, pair => Descriptor(pair.Key, pair.Value), StringComparer.Ordinal);

    private static SafeTensorDescriptor Descriptor(string name, TensorShape shape, DType? dtype = null, long? bytes = null) => new()
    {
        Name = name, DType = dtype ?? DType.F32, Shape = shape, DataOffset = 0,
        ByteLength = bytes ?? Tensor.ComputeByteSize(shape, dtype ?? DType.F32),
    };
}
