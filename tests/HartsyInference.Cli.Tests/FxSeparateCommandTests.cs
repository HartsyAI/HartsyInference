using HartsyInference.Cli.Commands;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Cli.Tests;

public sealed class FxSeparateCommandTests
{
    [Theory]
    [InlineData("deformer:deformer_s", "cuda", "cuda")]
    [InlineData("deformer:deformer_m", "cpu", "cpu")]
    [InlineData("deformer", "cuda", "cuda")]
    [InlineData("kim-vocal-2", "cuda", "cuda")]
    [InlineData("voice-isolator", "cuda", "cuda")]
    [InlineData("demucs:htdemucs_6s", "cuda", "cpu")]
    public void HonorsBackendForDeviceSeparators(string selector, string requested, string expected)
    {
        ModelSpec spec = ModelResolver.Resolve(selector, null, Modality.Fx);
        Assert.Equal(expected, FxSeparateCommand.SelectBackend(spec, requested));
    }
}
