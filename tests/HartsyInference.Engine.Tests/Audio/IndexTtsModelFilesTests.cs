using HartsyInference.Engine.Audio;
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
}
