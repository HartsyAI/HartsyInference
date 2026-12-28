using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class StandaloneMemoryPreviewTests
{
    [Theory]
    [InlineData(Modality.Fx)]
    [InlineData(Modality.VoiceConvert)]
    [InlineData(Modality.Signal)]
    [InlineData(Modality.World)]
    [InlineData(Modality.Decision)]
    [InlineData(Modality.Restore)]
    [InlineData(Modality.LiveMusic)]
    public async Task MissingProfileCannotFallThroughToAnImageLoader(Modality modality)
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Modality = modality, Requested = "other", LocalPath = "not-an-image.safetensors" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Null(fit.Estimate);
        Assert.Null(fit.Audio);
        Assert.Contains(modality.ToString(), fit.Reason);
        NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.EstimateAsync(spec, new(1, 1)));
        Assert.Equal(fit.Reason, error.Message);
    }

    [Fact]
    public async Task SeparatorPreviewRequiresLocalWeightsAndRejectsUnconsumedRequests()
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Modality = Modality.Fx, Requested = "deformer:deformer_s" };
        MemoryFit result = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1));
        Assert.Equal(MemoryFitVerdict.Unknown, result.Verdict);
        Assert.Contains("local", result.Reason);
        foreach (MemoryEstimateRequest work in new MemoryEstimateRequest[]
        {
            new(1, 1, Batch: 2), new(1, 1) { SpeechText = "hello" }, new(1, 1) { Duration = 5 }, new(512, 512),
        })
            await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(spec, work));
    }
}
