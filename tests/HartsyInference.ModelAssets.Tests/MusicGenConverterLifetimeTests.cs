using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class MusicGenConverterLifetimeTests
{
    [Fact]
    public void MalformedProjectionReleasesMappingBeforeRetry()
    {
        string root = Directory.CreateTempSubdirectory("musicgen-load-").FullName;
        string path = Path.Combine(root, "model.safetensors");
        try
        {
            using Tensor malformed = new(new TensorShape(5, 2), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                ["transformer.layers.0.self_attn.in_proj_weight"] = malformed,
            });
            Assert.Throws<InvalidDataException>(() => MusicGenCheckpointConverter.LoadDecoderAny(path));
            // A failed map must not keep the file open or publish its raw tensors to the next attempt.
            File.Delete(path);
            using Tensor valid = new(new TensorShape(2), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["decoder.model.decoder.layer_norm.weight"] = valid });
            (Dictionary<string, Tensor> weights, IDisposable loader) = MusicGenCheckpointConverter.LoadDecoderAny(path);
            using (loader) Assert.Contains("model.decoder.layer_norm.weight", weights.Keys);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
