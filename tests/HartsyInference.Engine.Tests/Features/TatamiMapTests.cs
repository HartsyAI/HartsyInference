using System.Buffers.Binary;
using System.IO.Compression;
using HartsyInference.Engine.Features;

namespace HartsyInference.Engine.Tests;

[Trait("Category", "SyntheticSmoke")]
public sealed class TatamiMapTests
{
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
