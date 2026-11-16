using HartsyInference.Cli.Infra;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Which audio assets count as already present: a shard or shard index is covered once the repo's merged
/// <c>model.safetensors</c> is on disk, and nothing else is.</summary>
public sealed class ModelAcquisitionMergedCoverageTests
{
    private const string Repo = "/models/audio/tts/microsoft--VibeVoice-1.5B";

    [Theory]
    [InlineData("model-00001-of-00003.safetensors")]
    [InlineData("model-00003-of-00003.safetensors")]
    [InlineData("model.safetensors.index.json")]
    public void ShardAndIndexAreCoveredWhenTheMergedFileIsOnDisk(string asset)
    {
        string path = Path.Combine(Repo, asset);
        Func<string, bool> exists = p => p == Path.Combine(Repo, "model.safetensors");

        Assert.True(ModelAcquisition.IsCoveredByMergedFile(path, exists));
    }

    [Theory]
    [InlineData("model-00001-of-00003.safetensors")]
    [InlineData("model.safetensors.index.json")]
    public void ShardAndIndexAreNotCoveredWithoutTheMergedFile(string asset)
    {
        string path = Path.Combine(Repo, asset);

        Assert.False(ModelAcquisition.IsCoveredByMergedFile(path, _ => false));
    }

    [Fact]
    public void ConfigsAndTokenizersAreNeverCoveredByTheMergedFile()
    {
        string path = Path.Combine(Repo, "config.json");

        Assert.False(ModelAcquisition.IsCoveredByMergedFile(path, _ => true));
    }

    [Fact]
    public void TheMergedFileItselfIsNotTreatedAsCovered()
    {
        string path = Path.Combine(Repo, "model.safetensors");

        Assert.False(ModelAcquisition.IsCoveredByMergedFile(path, _ => true));
    }
}
