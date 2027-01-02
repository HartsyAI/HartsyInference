using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests;

public sealed class SamplingCheckpointTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory();

    [Fact]
    public void RestoresOnlyMatchingCompleteSteps()
    {
        using Tensor video = new(new TensorShape(2), DType.F32);
        using Tensor audio = new(new TensorShape(3), DType.F32);
        SamplingCheckpoint Open(string key) => new(_directory.FullName, key, 6, new() { ["video"] = video, ["audio"] = audio });
        using (SamplingCheckpoint writer = Open("A"))
        {
            Assert.Equal(0, writer.Restore());
            Assert.Throws<IOException>(() => Open("A"));
            video.AsSpan<float>().Fill(1);
            audio.AsSpan<float>().Fill(2);
            writer.Save(1);
            video.AsSpan<float>().Fill(3);
            writer.Save(2);
        }
        video.AsSpan<float>().Clear();
        audio.AsSpan<float>().Clear();
        using (SamplingCheckpoint wrong = Open("B"))
            Assert.Throws<InvalidDataException>(() => wrong.Restore());
        using (SamplingCheckpoint reader = Open("A"))
        {
            Assert.Equal(2, reader.Restore());
            Assert.Equal(new float[] { 3, 3 }, video.AsSpan<float>().ToArray());
            Assert.Equal(new float[] { 2, 2, 2 }, audio.AsSpan<float>().ToArray());
        }
        string path = _directory.GetFiles("*.safetensors").Single().FullName;
        byte[] data = File.ReadAllBytes(path);
        data[^1] ^= 1;
        File.WriteAllBytes(path, data);
        video.AsSpan<float>().Clear();
        using SamplingCheckpoint damaged = Open("A");
        Assert.Throws<InvalidDataException>(() => damaged.Restore());
        Assert.Equal(0, video.AsSpan<float>()[0]);
    }

    [Fact]
    public void BindsInputsButAllowsPreviewAndChangingCacheBudgets()
    {
        string path = Path.Combine(_directory.FullName, "model");
        File.WriteAllText(path, "test");
        Magi2Request request = new(path, path, path, path, path, "Rain", 32, 32, 0.24, 42);
        string key = VideoService.SamplingIdentity(request);
        Assert.Equal(key, VideoService.SamplingIdentity(request with { PreviewCheckpoint = true, Memory = new() { ExpertCacheRam = "1GiB" } }));
        Assert.NotEqual(key, VideoService.SamplingIdentity(request with { Prompt = "Sun" }));
        Assert.NotEqual(key, VideoService.SamplingIdentity(request with { Steps = 3 }));
        File.WriteAllText(path, "edit");
        Assert.NotEqual(key, VideoService.SamplingIdentity(request));
    }

    public void Dispose() => _directory.Delete(recursive: true);
}
