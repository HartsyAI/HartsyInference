using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class Hunyuan3DWorkspaceTests
{
    private static Hunyuan3DConfig Turbo => Hunyuan3DConfig.Hunyuan3D2 with
    {
        GeoDownsample = 2, GeoMlpRatio = 1, GeoLnPost = false,
    };

    [Theory]
    [InlineData(0, null)]
    [InlineData(-1, 0)]
    [InlineData(128, -1)]
    public void DenseCpuUsesResolvedGridAndChunkAndReleasesLatentBlocksBeforeQueries(int grid, int? chunk)
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2 with { GridResolution = 128 };
        Hunyuan3DWorkspace workspace = Hunyuan3DWorkspace.Estimate(config, false, grid, true, chunk);
        const long field = 128L * 128 * 128;
        const long latentAndKv = 3072L * (64 + 2 * 1024);
        const long coordinates = 4096L * (3 + 3);
        const long queryMlp = 4096L * (1024 + 2 * 4096);
        Assert.Equal(128, workspace.FieldAxis);
        Assert.Equal((field + latentAndKv + coordinates + queryMlp) * sizeof(float), workspace.DecodeBytes);
        Assert.Equal(field * sizeof(float), workspace.SurfaceBytes);
        Assert.Equal(workspace.DecodeBytes, workspace.PeakBytes);
    }

    [Fact]
    public void SmallCpuQueryCanPeakDuringLatentProcessingBeforeTheGridExists()
    {
        Hunyuan3DWorkspace workspace = Hunyuan3DWorkspace.Estimate(Hunyuan3DConfig.Hunyuan3D2, false, 32, true, 256);
        Assert.Equal(3072L * (64 + 1024 + 1024 + 4096 + 4096) * sizeof(float), workspace.PeakBytes);
    }

    [Fact]
    public void DenseGpuOnlyChargesHostBuffersAtTheActualEndpoint()
    {
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2;
        Hunyuan3DWorkspace large = Hunyuan3DWorkspace.Estimate(config, false, 1024, false, 1024);
        Assert.Equal(4L << 30, large.SurfaceBytes);
        Assert.Equal(large.SurfaceBytes + 1024L * (3 + 3 + 2) * sizeof(float), large.PeakBytes);

        Hunyuan3DWorkspace tiny = Hunyuan3DWorkspace.Estimate(config, false, 2, false, 1024);
        Assert.Equal((8L + 3 * 1024 + 3 * 8) * sizeof(float), tiny.PeakBytes);
    }

    [Theory]
    [InlineData(256, 253, true)]
    [InlineData(256, 253, false)]
    [InlineData(1024, 1009, false)]
    public void FlashTransposeKeepsBothRoundedGridsAndOriginalKvOnly(int grid, int axis, bool cpu)
    {
        Hunyuan3DWorkspace workspace = Hunyuan3DWorkspace.Estimate(Turbo, true, grid, cpu, int.MaxValue);
        long field = (long)axis * axis * axis * sizeof(float);
        long tensors = 3072L * (2 * 512 + (cpu ? 64 : 0)) * sizeof(float);
        Assert.Equal(axis, workspace.FieldAxis);
        Assert.Equal(field, workspace.SurfaceBytes);
        Assert.Equal(2 * field + tensors, workspace.PeakBytes);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FlashCoarseGroupsChargeTheKvMirrorAndOnlyConcurrentQueryBuffers(bool cpu)
    {
        Hunyuan3DWorkspace workspace = Hunyuan3DWorkspace.Estimate(Turbo with { LatentTokens = 512 }, true, 64, cpu);
        const long rows = 16L * 16 * 16;
        const long bothKvPairs = 4L * 512 * 512;
        const long coarse = 64L + 64 * 64 * 64 + rows * (3 + 1 + 3);
        const long selection = rows * 512 + 2 * 256 * 512 + 64 + 2 * 512;
        const long cpuMlpAndLatents = rows * (512 + 2 * 512) + 512 * 64;
        Assert.Equal(64, workspace.FieldAxis);
        Assert.Equal((coarse + bothKvPairs + (cpu ? cpuMlpAndLatents : selection)) * sizeof(float), workspace.PeakBytes);
    }

    [Theory]
    [InlineData(false, 1291)]
    [InlineData(true, 2)]
    [InlineData(true, int.MaxValue)]
    public void InvalidExplicitAndDefaultGridsFailBeforeAllocation(bool flash, int grid)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Hunyuan3DWorkspace.Estimate(Turbo, flash, grid, false));
        Assert.Throws<ArgumentOutOfRangeException>(() => Hunyuan3DWorkspace.Estimate(Turbo with { GridResolution = grid }, flash, 0, false));
    }

    [Fact]
    public void DenseChunkCannotOverflowItsCoordinateArray()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Hunyuan3DWorkspace.Estimate(Turbo, false, 256, false, int.MaxValue));
    }

    [Theory]
    [InlineData(false, 256)]
    [InlineData(true, 253)]
    public void UnprofiledWeightsStillRequireTheActualOutputField(bool flash, int axis)
    {
        long bytes = (long)axis * axis * axis * sizeof(float);
        Hunyuan3DWorkspace expected = new(axis, flash ? 2 * bytes : bytes, bytes);
        Assert.Equal(expected, Hunyuan3DWorkspace.Estimate(Turbo, flash, 0, true, fieldOnly: true));
        Assert.Equal(expected, Hunyuan3DWorkspace.Estimate(Turbo, flash, 256, false, 1024, fieldOnly: true));
        Assert.Throws<ArgumentOutOfRangeException>(() => Hunyuan3DWorkspace.Estimate(Turbo, flash, int.MaxValue, false, fieldOnly: true));
    }
}
