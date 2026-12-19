using HartsyInference.Audio.Cache;
using Xunit;

namespace HartsyInference.Audio.Tests.Cache;

public sealed class AudioAlternativeFilesTests
{
    [Fact]
    public void FindsAlternativeAndPrefersOriginalWhenBothExist()
    {
        string directory = Path.Combine(Path.GetTempPath(), "audio-alternatives-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string original = Path.Combine(directory, "model.pth");
            string alternative = Path.Combine(directory, "model.safetensors");
            Assert.Null(AudioModelCache.FindLocalFile(directory, "model.pth", ["model.safetensors"]));
            File.WriteAllText(alternative, "fixture");
            Assert.Equal(alternative, AudioModelCache.FindLocalFile(directory, "model.pth", ["model.safetensors"]));
            File.WriteAllText(original, "fixture");
            Assert.Equal(original, AudioModelCache.FindLocalFile(directory, "model.pth", ["model.safetensors"]));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void IgnoresDanglingLinksWhenCheckingAlternatives()
    {
        if (OperatingSystem.IsWindows()) return;
        string directory = Path.Combine(Path.GetTempPath(), "audio-alternatives-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.CreateSymbolicLink(Path.Combine(directory, "model.safetensors"), Path.Combine(directory, "missing"));
            Assert.Null(AudioModelCache.FindLocalFile(directory, "model.pth", ["model.safetensors"]));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

}
