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
    public void TheBound_CountsTheBlockOrTheUpsampleStep_WhicheverIsBigger()
    {
        // 1000 voxels, 64 channels, next level 128, two blocks: a block holds (3 + 2 * 4) * 64 = 704 features per voxel; the upsample step holds 64 + 2 * 8 * 128 + 8 = 2120.
        long bound = ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(0, 1000, 64, 128, 2, 16));
        Assert.Equal(1000L * (2120 * 4 + 27 * 4), bound);

        // The last level has no upsample step: only its blocks count, and none means only the neighbour table.
        Assert.Equal(1000L * (11 * 64 * 4 + 27 * 4), ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(4, 1000, 64, 0, 4, 512)));
        Assert.Equal(1000L * 27 * 4, ShapeVaeMemory.LevelUpperBound(new ShapeVaeLevel(4, 1000, 64, 0, 0, 512)));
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
