using System.Reflection;
using HartsyInference.Audio.Models.ControlFoley;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class ControlFoleyCheckpointTests
{
    [Theory]
    [InlineData(".pth")]
    [InlineData(".pt")]
    [InlineData(".safetensors")]
    public void ConvertedWeightsLoadAtTheirNativeCachePath(string extension)
    {
        string path = Path.Combine(Path.GetTempPath(), $"controlfoley-{Guid.NewGuid():N}{extension}");
        try
        {
            using Tensor source = new(new TensorShape(2), DType.F32);
            source.AsSpan<float>()[0] = 1.25f;
            source.AsSpan<float>()[1] = -2.5f;
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["weight"] = source });
            using ControlFoleyAudioDecoder decoder = new();
            MethodInfo open = typeof(ControlFoleyAudioDecoder).GetMethod("Open", BindingFlags.Instance | BindingFlags.NonPublic)!;
            Dictionary<string, Tensor> weights = (Dictionary<string, Tensor>)open.Invoke(decoder, [path])!;
            Assert.Equal(new float[] { 1.25f, -2.5f }, weights["weight"].AsSpan<float>().ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
