using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;

namespace HartsyInference.ThreeD.Tests.TrellisV2;

/// <summary>The per-level report of the shape decoder and the memory bound a caller compares with the device before a level runs.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class ShapeVaeLevelHookTests
{
    private const int LatentRes = 4;

    private static (ShapeVaeDecoder Decoder, SparseTensor Latent) Build(int seed)
    {
        Random rng = new(seed);
        int[] coords = ShapeVaeTestData.RandomCoords(rng, 10, LatentRes);
        Tensor feats = ShapeVaeTestData.RandomFeats(rng, 10, 4, -1, 1);
        (_, Dictionary<string, Tensor> decW) = ShapeVaeTestData.RandomPair(ShapeVaeTestData.Encoder(), ShapeVaeTestData.Decoder(), seed: seed + 10);
        return (new ShapeVaeDecoder(ShapeVaeTestData.Decoder(), decW), ShapeVaeTestData.Sparse(coords, LatentRes, feats));
    }

    [Fact]
    public void EveryLevelIsReportedBeforeItRuns_WithTheVoxelsThatEnterIt()
    {
        (ShapeVaeDecoder decoder, SparseTensor latent) = Build(21);
        using ShapeVaeDecoder owned = decoder;
        CpuBackend backend = new();
        List<ShapeVaeLevel> seen = [];

        SparseTensor head = decoder.Decode(backend, latent, null, seen.Add);

        Assert.Equal(3, seen.Count);
        ShapeVaeDecoderConfig config = ShapeVaeTestData.Decoder();
        for (int i = 0; i < seen.Count; i++)
        {
            Assert.Equal(i, seen[i].Level);
            Assert.Equal(config.ModelChannels[i], seen[i].Channels);
            Assert.Equal(config.NumBlocks[i], seen[i].Blocks);
            Assert.Equal(LatentRes << i, seen[i].Resolution);
            Assert.Equal(i < 2 ? config.ModelChannels[i + 1] : 0, seen[i].NextChannels);
        }

        Assert.Equal(latent.Count, seen[0].Voxels);
        Assert.Equal(decoder.Upsample(backend, latent, 1).Length / 4, seen[1].Voxels);
        Assert.Equal(decoder.Upsample(backend, latent, 2).Length / 4, seen[2].Voxels);
        Assert.Equal(head.Count, seen[2].Voxels);
        head.Feats.Dispose();
        latent.Feats.Dispose();
    }

    [Fact]
    public void TheReportChangesNothingInTheResult()
    {
        (ShapeVaeDecoder decoder, SparseTensor latent) = Build(22);
        using ShapeVaeDecoder owned = decoder;
        CpuBackend backend = new();

        SparseTensor plain = decoder.Decode(backend, latent);
        SparseTensor hooked = decoder.Decode(backend, latent, null, _ => { });

        Assert.Equal(plain.Coords, hooked.Coords);
        Assert.Equal(Trellis2TestData.ToArray(plain.Feats), Trellis2TestData.ToArray(hooked.Feats));
        plain.Feats.Dispose();
        hooked.Feats.Dispose();
        latent.Feats.Dispose();
    }

    [Fact]
    public void AnExceptionFromTheHook_EndsTheDecodeAtThatLevel()
    {
        (ShapeVaeDecoder decoder, SparseTensor latent) = Build(23);
        using ShapeVaeDecoder owned = decoder;
        int calls = 0;

        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => decoder.Decode(new CpuBackend(), latent, null, level =>
        {
            calls++;
            if (level.Level == 1)
            {
                throw new InvalidOperationException("level 1 does not fit");
            }
        }));

        Assert.Equal("level 1 does not fit", error.Message);
        Assert.Equal(2, calls);
        latent.Feats.Dispose();
    }

    [Fact]
    public void TheBound_AddsTheLevelsWeights_AndCoversWhatTheReviewMeasuredAsMissed()
    {
        ShapeVaeLevel plain = new(3, 1000, 128, 64, 8, 256);
        ShapeVaeLevel weighted = plain with { WeightBytes = 1_000_000_000 };
        Assert.Equal(1_000_000_000, ShapeVaeMemory.LevelUpperBound(weighted) - ShapeVaeMemory.LevelUpperBound(plain));

        // The upsample step of a 128 to 64 level holds, per voxel, the biased convolution output, its input, the skip and the activated copy at eight children each: well over 17 * 64 floats.
        Assert.True(ShapeVaeMemory.LevelUpperBound(plain) - ShapeVaeMemory.ConvolutionWorkspaceBytes >= 1000L * 17 * 64 * 4);

        // The last level (64 wide, no blocks) holds its input, the normed copy and the seven-wide head: at least 284 bytes per voxel, not the 108 of the neighbour table alone.
        ShapeVaeLevel last = new(4, 1000, 64, 0, 0, 512, 0, 7);
        Assert.True(ShapeVaeMemory.LevelUpperBound(last) - ShapeVaeMemory.ConvolutionWorkspaceBytes >= 1000L * 284);

        // A level with blocks holds the ConvNeXt block's eleven C floats per voxel, and a wider level more.
        Assert.True(ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(0, 1000, 256, 0, 4, 64)) > ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(0, 1000, 128, 0, 4, 64)));
        Assert.True(ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(0, 1000, 128, 0, 4, 64)) - ShapeVaeMemory.ConvolutionWorkspaceBytes >= 1000L * 11 * 128 * 4);
    }

    [Fact]
    public void TheWeightBytesOfALevel_AreWhatItsCheckpointTensorsHold()
    {
        ShapeVaeDecoderConfig config = ShapeVaeTestData.Decoder();
        (_, Dictionary<string, Tensor> weights) = ShapeVaeTestData.RandomPair(ShapeVaeTestData.Encoder(), config, seed: 3);
        long[] expected = new long[config.ModelChannels.Length];
        foreach ((string key, Tensor tensor) in weights)
        {
            string[] parts = key.Split('.');
            int level = parts[0] switch
            {
                "blocks" => int.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture),
                "from_latent" => 0,
                "output_layer" => expected.Length - 1,
                _ => throw new InvalidOperationException($"unexpected decoder key {key}"),
            };
            expected[level] += tensor.Shape.ElementCount * sizeof(float);
        }

        Assert.Equal(expected, ShapeVaeMemory.LevelWeightBytes(config));
        Assert.All(expected, bytes => Assert.True(bytes > 0));
    }

    [Fact]
    public void EveryReportedLevel_CarriesItsWeightBytes_AndTheLastOneItsHead()
    {
        (ShapeVaeDecoder decoder, SparseTensor latent) = Build(24);
        using ShapeVaeDecoder owned = decoder;
        List<ShapeVaeLevel> seen = [];

        decoder.Decode(new CpuBackend(), latent, null, seen.Add).Feats.Dispose();

        Assert.Equal(ShapeVaeMemory.LevelWeightBytes(ShapeVaeTestData.Decoder()), seen.Select(l => l.WeightBytes));
        Assert.Equal(new[] { 0, 0, ShapeVaeTestData.Decoder().OutputChannels }, seen.Select(l => l.OutputChannels));
        latent.Feats.Dispose();
    }

    [Fact]
    public void Fits_RefusesWhatTheBoundExceeds_AndNeverRefusesADeviceThatReportsNothing()
    {
        ShapeVaeLevel level = new(1, 1000, 64, 128, 2, 32);
        long bound = ShapeVaeMemory.LevelUpperBound(level);

        Assert.True(ShapeVaeMemory.Fits(level, bound));
        Assert.False(ShapeVaeMemory.Fits(level, bound - 1));
        Assert.True(ShapeVaeMemory.Fits(level, 0));
        Assert.True(ShapeVaeMemory.Fits(level, -1));
    }

    [Fact]
    public void TheProjection_GrowsByTheFactor_AndStopsAtTheGrid()
    {
        ShapeVaeDecoderConfig config = ShapeVaeTestData.Decoder();

        IReadOnlyList<ShapeVaeLevel> surface = ShapeVaeMemory.Project(config, 10, 32, 4);
        Assert.Equal(new[] { 10, 40, 160 }, surface.Select(l => l.Voxels));
        Assert.Equal(new[] { 32, 64, 128 }, surface.Select(l => l.Resolution));

        // 4 voxels per edge hold at most 64; the next level's grid holds 512, so 8x growth from 60 is cut at the grid's size.
        IReadOnlyList<ShapeVaeLevel> volume = ShapeVaeMemory.Project(config, 60, 4, 8);
        Assert.Equal(new[] { 60, 480, 3840 }, volume.Select(l => l.Voxels));
        IReadOnlyList<ShapeVaeLevel> capped = ShapeVaeMemory.Project(config, 64, 4, 8);
        Assert.Equal(new[] { 64, 512, 4096 }, capped.Select(l => l.Voxels));
        Assert.Contains("bound GB", ShapeVaeMemory.Describe(capped));
    }
}
