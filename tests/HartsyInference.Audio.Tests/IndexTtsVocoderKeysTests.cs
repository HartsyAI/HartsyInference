using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class IndexTtsVocoderKeysTests
{
    [Fact]
    public void FlatKeysArePrefixedWithoutCopyingOrDisposingTensors()
    {
        using Tensor tensor = new(new TensorShape(1), DType.F32);
        Dictionary<string, Tensor> flat = new() { ["conv_pre.bias"] = tensor, ["speaker_encoder.bias"] = tensor };

        Dictionary<string, Tensor> mapped = IndexTtsPipeline.NormalizeVocoderKeys(flat);

        Assert.Same(tensor, mapped["generator.conv_pre.bias"]);
        Assert.Same(tensor, mapped["generator.speaker_encoder.bias"]);
        Assert.Same(tensor, flat["conv_pre.bias"]);
    }

    [Fact]
    public void WrappedKeysKeepTheirOriginalDictionary()
    {
        using Tensor tensor = new(new TensorShape(1), DType.F32);
        Dictionary<string, Tensor> wrapped = new() { ["generator.conv_pre.bias"] = tensor };

        Assert.Same(wrapped, IndexTtsPipeline.NormalizeVocoderKeys(wrapped));
    }

    [Fact]
    public void UnknownLayoutReportsBothExpectedKeys()
    {
        InvalidDataException error = Assert.Throws<InvalidDataException>(() =>
            IndexTtsPipeline.NormalizeVocoderKeys(new Dictionary<string, Tensor>()));

        Assert.Contains("conv_pre.bias", error.Message);
        Assert.Contains("generator.conv_pre.bias", error.Message);
    }

}
