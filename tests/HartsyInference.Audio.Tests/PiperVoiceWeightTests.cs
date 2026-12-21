using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class PiperVoiceWeightTests
{
    [Theory]
    [InlineData(".onnx")]
    [InlineData(".safetensors")]
    public void ResolvedWeightsKeepTheirNamesAndValuesAtEitherPath(string extension)
    {
        string path = Path.Combine(Path.GetTempPath(), $"piper-{Guid.NewGuid():N}{extension}");
        try
        {
            const string name = "dec.conv_pre.weight";
            using Tensor source = new(new TensorShape(2), DType.F32);
            source.AsSpan<float>()[0] = 1.25f;
            source.AsSpan<float>()[1] = -0.5f;
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [name] = source });

            using IDisposable loader = PiperPipeline.LoadVoiceWeights(path, out Dictionary<string, Tensor> weights);
            Assert.Single(weights);
            Assert.Equal(source.AsReadOnlySpan<float>().ToArray(), weights[name].AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
