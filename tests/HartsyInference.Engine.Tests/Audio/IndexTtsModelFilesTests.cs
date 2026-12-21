using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class IndexTtsModelFilesTests
{
    [Fact]
    public void CatalogRecognizesTheInstalledConvertedVocoderWithoutUnusedFiles()
    {
        CatalogEntry entry = ModelCatalog.Find("indextts")!;
        Assert.Equal(3, entry.Assets.Count);
        ModelAsset vocoder = Assert.Single(entry.Assets, asset => asset.Role == "vocoder");
        Assert.Equal(IndexTtsModel.BigVganFile, vocoder.RepoPath);
        Assert.Equal(new[] { IndexTtsModel.BigVganSafeTensorsFile }, vocoder.AudioAlternativeRepoPaths);
    }
}
