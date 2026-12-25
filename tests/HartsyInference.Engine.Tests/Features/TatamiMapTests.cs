using System.Buffers.Binary;
using System.IO.Compression;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests;

[Trait("Category", "SyntheticSmoke")]
public sealed class TatamiMapTests
{
    [Fact]
    public void RequestRejectsInvalidTexturesAndMapsBeforeLoadingWeights()
    {
        ImageData texture = new() { Width = 32, Height = 16, Rgb = new byte[32 * 16 * 3] };
        MaterialRequest request = new() { Texture = texture, Maps = ["height", "normal", "ao"] };
        Assert.Equal(request.Maps, TatamiMaterial.Validate(request).Select(map => map.Name));
        Assert.Throws<ArgumentException>(() => TatamiMaterial.Validate(request with { Maps = [] }));
        Assert.Throws<ArgumentException>(() => TatamiMaterial.Validate(request with { Maps = ["normal", "normal"] }));
        Assert.Throws<ArgumentException>(() => TatamiMaterial.Validate(request with { Maps = ["../height"] }));
        Assert.Throws<ArgumentException>(() => TatamiMaterial.Validate(request with { Texture = texture with { Width = 8, Height = 64 } }));
        Assert.Throws<ArgumentException>(() => TatamiMaterial.Validate(request with { Texture = texture with { Rgb = [] } }));
    }

    [Fact]
    public async Task CancelledSelectionNeverLoadsModels()
    {
        using InferenceEngine engine = new("cpu");
        MaterialRequest request = new() { Texture = new() { Width = 16, Height = 16, Rgb = new byte[768] } };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            engine.Images.GenerateMaterialAsync(request, new CancellationToken(true)));
    }

    [Theory]
    [InlineData("basecolor", "albedo", "albedo", 3, 8)]
    [InlineData("normal", "normals", "normals", 3, 8)]
    [InlineData("roughness", "albedo", "albedo", 1, 8)]
    [InlineData("height", "depth", "depth_log_stage2", 1, 16)]
    [InlineData("ao", "depth", "depth_log_stage2", 1, 8)]
    public void MapUsesOneAdapterAndTheMatchingDecoder(string name, string conditioning, string vae, int channels, int bits)
    {
        TatamiMap map = TatamiMap.Resolve(name);
        Assert.Equal($"loras/comfy_tatami_{name}.safetensors", map.Adapter);
        Assert.Equal($"embeddings/marigold_v2_{conditioning}_conditioning.safetensors", map.Embedding);
        Assert.Equal($"vae/marigold_v2_{vae}_vae.safetensors", map.Autoencoder);
        Assert.Equal(channels, map.Channels);
        Assert.Equal(bits, map.Bits);
    }

    [Fact]
    public void HeightKeepsSixteenBitsInNetworkOrderAcrossRows()
    {
        byte[] png = TatamiMap.Resolve("height").EncodePng([0, 0, 0, 0.5f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f, 1, 1, 1], 2, 2);
        Assert.Equal(16, png[24]);
        Assert.Equal(0, png[25]);
        Assert.Equal(new byte[] { 0, 255, 255, 127, 255, 0, 191, 255, 0, 0 }, Rows(png));
        Assert.Equal(new byte[3], Rows(TatamiMap.Resolve("height").EncodePng([0.5f, 0.5f, 0.5f], 1, 1)));
    }

    [Fact]
    public void OnlyBasecolorAppliesTheSrgbTransfer()
    {
        Assert.Equal(new byte[] { 0, 187, 187, 187 }, Rows(TatamiMap.Resolve("basecolor").EncodePng([0.5f, 0.5f, 0.5f], 1, 1)));
        Assert.Equal(new byte[] { 0, 127, 255, 127 }, Rows(TatamiMap.Resolve("normal").EncodePng([0.5f, 0.7f, 0.5f], 1, 1)));
        foreach (string name in new[] { "roughness", "ao" })
            Assert.Equal(new byte[] { 0, 76 }, Rows(TatamiMap.Resolve(name).EncodePng([1, 0, 0], 1, 1)));
    }

    [Fact]
    public void InvalidDataAndCancellationDoNotProduceAPng()
    {
        Assert.Throws<ArgumentException>(() => TatamiMap.Resolve("../ao"));
        Assert.Throws<ArgumentException>(() => PngEncoder.EncodeGray([1], 1, 1, 16));
        Assert.Throws<ArgumentOutOfRangeException>(() => PngEncoder.EncodeGray([1], 1, 1, 12));
        Assert.Throws<InvalidDataException>(() => TatamiMap.Resolve("normal").EncodePng([float.NaN, 0, 1], 1, 1));
        Assert.Throws<OperationCanceledException>(() => TatamiMap.Resolve("height").EncodePng([0, 0, 0], 1, 1, new(true)));
    }

    private static byte[] Rows(byte[] png)
    {
        int length = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(33));
        using MemoryStream data = new(png, 41, length);
        using ZLibStream stream = new(data, CompressionMode.Decompress);
        using MemoryStream decoded = new();
        stream.CopyTo(decoded);
        return decoded.ToArray();
    }
}
