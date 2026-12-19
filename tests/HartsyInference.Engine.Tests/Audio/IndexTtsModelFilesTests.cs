using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class IndexTtsModelFilesTests
{
    [Fact]
    public void ExistingOriginalTakesPrecedenceOverConvertedVocoder()
    {
        Assert.Equal(IndexTtsModel.BigVganFile, IndexTtsModel.SelectVocoderFile(_ => true));
    }

    [Fact]
    public void ExistingConvertedVocoderIsSelected()
    {
        Assert.Equal(IndexTtsModel.BigVganSafeTensorsFile,
            IndexTtsModel.SelectVocoderFile(name => name == IndexTtsModel.BigVganSafeTensorsFile));
    }

    [Fact]
    public void MissingFilesRetainOriginalDownloadChoice()
    {
        Assert.Equal(IndexTtsModel.BigVganFile, IndexTtsModel.SelectVocoderFile(_ => false));
    }

    [Fact]
    public void CatalogRecognizesTheInstalledConvertedVocoderWithoutUnusedFiles()
    {
        CatalogEntry entry = ModelCatalog.Find("indextts")!;
        Assert.Equal(3, entry.Assets.Count);
        ModelAsset vocoder = Assert.Single(entry.Assets, asset => asset.Role == "vocoder");
        string directory = Path.Combine(Path.GetTempPath(), "indextts-assets-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            Assert.False(vocoder.IsAudioAvailableIn(directory));
            File.WriteAllText(Path.Combine(directory, IndexTtsModel.BigVganSafeTensorsFile), "fixture");
            Assert.True(vocoder.IsAudioAvailableIn(directory));
            File.Delete(Path.Combine(directory, IndexTtsModel.BigVganSafeTensorsFile));
            File.WriteAllText(Path.Combine(directory, IndexTtsModel.BigVganFile), "fixture");
            Assert.True(vocoder.IsAudioAvailableIn(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

}
