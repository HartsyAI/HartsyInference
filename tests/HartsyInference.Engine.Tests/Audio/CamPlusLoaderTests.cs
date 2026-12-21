using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio.Wake.Speakers;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class CamPlusLoaderTests
{
    [Theory]
    [InlineData("campplus_cn_common.bin")]
    [InlineData("campplus_cn_common.safetensors")]
    public void ReadsStandaloneSafetensorsBeforeCheckingForMissingLayers(string name)
    {
        string folder = Directory.CreateTempSubdirectory().FullName;
        try
        {
            string path = Path.Combine(folder, name);
            using Tensor marker = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["xvector.dense.linear.weight"] = marker });

            // An incomplete standalone encoder must reach layer validation in both cache layouts.
            KeyNotFoundException error = Assert.Throws<KeyNotFoundException>(() => CamPlusLoader.Load(path, "test", 192));
            Assert.Contains("head.conv1.weight", error.Message);
            Assert.DoesNotContain("speaker_encoder.", error.Message);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
