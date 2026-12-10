using HartsyInference.LLM.Models.Ergo;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Ergo;

public sealed class ErgoLayerBytesTests
{
    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", name);

    [Theory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void LayerBytes_AddUpToTheCheckpoint_ExceptTheRouterWidenedToF32(string layout)
    {
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(Dir(layout), "config.json"));
        using ShardedSafeTensorSet shards = ShardedSafeTensorSet.OpenIndex(Dir(layout));
        long all = shards.Inventory.Values.Sum(static l => l.ByteLength);
        long routers = shards.Inventory.Where(static kv => kv.Key.EndsWith("gate_kernel", StringComparison.Ordinal)).Sum(static kv => kv.Value.ByteLength);

        ErgoLayerBytes bytes = ErgoLayerBytes.Read(Dir(layout), config);

        Assert.Equal(all + routers, bytes.Layers.Sum() + bytes.HeadBytes + bytes.HostBytes);
        Assert.Equal(config.NumHiddenLayers, bytes.Layers.Count);
        Assert.True(bytes.HostBytes > 0 && bytes.HeadBytes > 0);
    }

    [Fact]
    public void TheDenseFirstLayer_DiffersFromAMoeLayer_SoAnAverageWouldMisplan()
    {
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(Dir("mxfp4"), "config.json"));

        ErgoLayerBytes bytes = ErgoLayerBytes.Read(Dir("mxfp4"), config);

        Assert.NotEqual(bytes.Layers[0], bytes.Layers[1]);
        Assert.Equal(bytes.Layers[1], bytes.Layers[2]);
    }

    [Fact]
    public void WideningCountsEveryBf16MatrixTwice()
    {
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(Dir("bf16"), "config.json"));

        long stored = ErgoLayerBytes.Read(Dir("bf16"), config).DeviceBytes;
        long widened = ErgoLayerBytes.Read(Dir("bf16"), config, widenToF32: true).DeviceBytes;

        Assert.True(widened > stored);
    }
}
