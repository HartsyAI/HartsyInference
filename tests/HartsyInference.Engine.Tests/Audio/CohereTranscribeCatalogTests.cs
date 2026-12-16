using HartsyInference.Audio.Pipelines;
using HartsyInference.Engine.Audio;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>Which Cohere Transcribe checkpoint a model id, a variant or a repo id names, and what each downloads.</summary>
public sealed class CohereTranscribeCatalogTests
{
    [Theory]
    [InlineData("coheretranscribe", "", CohereAsrPipeline.FullRepo)]
    [InlineData("cohere", "", CohereAsrPipeline.FullRepo)]
    [InlineData("coheretranscribe", "nano", CohereAsrPipeline.NanoRepo)]
    [InlineData("coheretranscribe", "Nano", CohereAsrPipeline.NanoRepo)]
    [InlineData("coheretranscribenano", "", CohereAsrPipeline.NanoRepo)]
    [InlineData("coheretranscribenano", "anything", CohereAsrPipeline.NanoRepo)]
    [InlineData("coheretranscribe", CohereAsrPipeline.NanoRepo, CohereAsrPipeline.NanoRepo)]
    public void TheIdAndVariant_ChooseTheCheckpoint(string id, string variant, string expected) =>
        Assert.Equal(expected, SttCatalog.Resolve(id).ResolveRepo(variant));

    [Fact]
    public void ARepoThatIsNotPinned_IsRefusedByName()
    {
        ArgumentException error = Assert.Throws<ArgumentException>(() => SttCatalog.Resolve("coheretranscribe").ResolveRepo("someone/else-transcribe"));
        Assert.Contains("someone/else-transcribe", error.Message);
    }

    [Fact]
    public async Task EachVariant_ListsOnlyItsOwnFiles_EachPinnedByDigest()
    {
        foreach ((string id, string repo) in new[] { ("coheretranscribe", CohereAsrPipeline.FullRepo), ("coheretranscribenano", CohereAsrPipeline.NanoRepo) })
        {
            SttModelDescriptor descriptor = SttCatalog.Resolve(id);
            IReadOnlyList<HartsyInference.Audio.Cache.AudioModelFile> files = await descriptor.ResolveFiles!("", CancellationToken.None);
            Assert.Equal(CohereAsrPipeline.ModelFiles(repo).Select(f => (f.Name, f.Sha256)), files.Select(f => (f.Name, f.Sha256)));
            Assert.All(files, f => Assert.False(string.IsNullOrEmpty(f.Sha256)));
        }
        Assert.NotEqual(
            CohereAsrPipeline.ModelFiles(CohereAsrPipeline.FullRepo).Single(f => f.Name == "model.safetensors").Sha256,
            CohereAsrPipeline.ModelFiles(CohereAsrPipeline.NanoRepo).Single(f => f.Name == "model.safetensors").Sha256);
    }

    [Fact]
    public void TheCatalogAssetsAndThePrefetch_UseTheSameCommitAndDigestAsTheLoadPath()
    {
        foreach ((string id, string repo) in new[] { ("coheretranscribe", CohereAsrPipeline.FullRepo), ("coheretranscribenano", CohereAsrPipeline.NanoRepo) })
        {
            HartsyInference.Engine.ModelAsset asset = HartsyInference.Engine.Registry.ModelCatalog.All.Single(c => c.Id == id).Assets.Single();
            Assert.Equal(repo, asset.Repo);
            Assert.Equal(CohereAsrPipeline.Revision(repo), asset.Revision);
            Assert.Equal(CohereAsrPipeline.ModelFiles(repo).Single(f => f.Name == "model.safetensors").Sha256, asset.Sha256);
            Assert.Equal(CohereAsrPipeline.Revision(repo), SttCatalog.Resolve(id).ResolveRevision!(""));
        }
    }
}
