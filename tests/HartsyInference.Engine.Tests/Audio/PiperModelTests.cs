using HartsyInference.Audio.Cache;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class PiperModelTests
{
    [Theory]
    [InlineData("piper", "en/en_US/lessac/medium/en_US-lessac-medium")]
    [InlineData("piper:default", "en/en_US/lessac/medium/en_US-lessac-medium")]
    [InlineData("piper:en_US-joe-medium", "en/en_US/joe/medium/en_US-joe-medium")]
    public async Task PrefetchUsesTheSelectedVoiceAndItsOwnConfiguration(string token, string stem)
    {
        using IDisposable local = DownloadPermission.LocalOnly();
        ModelSpec spec = new() { Requested = token, Modality = Modality.Speech };
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        TtsModelDescriptor descriptor = PiperModel.Descriptor;
        string variant = SpeechService.ResolveVariant(selector, descriptor, null);
        IReadOnlyList<AudioModelFile> files = await descriptor.ResolveFiles!(variant, default);
        Assert.Collection(files,
            config => Assert.Equal(stem + ".onnx.json", config.Name),
            weights => Assert.Equal(stem + ".onnx", weights.Name));
        Assert.All(files, file => Assert.True(file.Required));
    }

    [Theory]
    [InlineData(null, 1.2f)]
    [InlineData(1.0, 1.2f)]
    [InlineData(2.0, 0.6f)]
    [InlineData(0.5, 2.4f)]
    [InlineData(0.0, 1.2f)]
    [InlineData(double.PositiveInfinity, 1.2f)]
    [InlineData(0.01, 4.8f)]
    [InlineData(10.0, 0.3f)]
    public void SpeakingSpeedScalesTheVoiceDuration(double? speed, float expected)
    {
        Assert.Equal(expected, PiperModel.LengthScale(1.2f, speed));
    }
}
