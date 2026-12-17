using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The whole-timestep flow schedule against numpy's, recorded from PixVid's unchanged <c>sigma_schedule</c> by
/// <c>tests/python-reference/pixvid/dump_sampling.py tiny</c>: the three released shifts, and two schedules where cutting the timestep from a
/// float32 sigma gives another number.</summary>
public sealed class WholeTimestepFlowScheduleTests
{
    [Theory]
    [InlineData(50, 15)]
    [InlineData(50, 11)]
    [InlineData(50, 22)]
    [InlineData(111, 11)]
    [InlineData(185, 22)]
    public void SigmasAndTimestepsAreNumpysToTheBit(int steps, int shift)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(PixVidReference.FixtureDirectory, "sampling.safetensors"));
        using Tensor sigmas = loader.GetTensor($"schedule.{steps}.{shift}.sigmas"), timesteps = loader.GetTensor($"schedule.{steps}.{shift}.timesteps");

        WholeTimestepFlowSchedule schedule = WholeTimestepFlowSchedule.Build(steps, shift, PixVidRecipe.SigmaMax);

        Assert.Equal(sigmas.AsReadOnlySpan<float>().ToArray(), schedule.Sigmas());
        Assert.Equal(timesteps.AsReadOnlySpan<float>().ToArray(), schedule.Timesteps.Select(t => (float)t));
    }

    [Fact]
    public void TheModelIsAskedAtTheWholeTimestepOfTheStep()
    {
        WholeTimestepFlowSchedule schedule = WholeTimestepFlowSchedule.Build(50, 15, PixVidRecipe.SigmaMax);
        float[] sigmas = schedule.Sigmas();

        for (int i = 0; i < 50; i++) Assert.Equal(schedule.Timesteps[i] / 1000f, schedule.ModelSigma(sigmas[i]));
        Assert.Contains(Enumerable.Range(0, 50), i => schedule.ModelSigma(sigmas[i]) != sigmas[i]);
    }

    [Fact]
    public void ASigmaOffTheScheduleIsRefused()
    {
        WholeTimestepFlowSchedule schedule = WholeTimestepFlowSchedule.Build(4, 1);

        Assert.Throws<ArgumentException>(() => schedule.ModelSigma(0.3f));
        Assert.Throws<ArgumentException>(() => schedule.ModelSigma(0f));
    }

    [Theory]
    [InlineData(0, 1.0, 1.0)]
    [InlineData(4, 0.0, 1.0)]
    [InlineData(4, double.NaN, 1.0)]
    [InlineData(4, 1.0, 1.5)]
    public void AnImpossibleScheduleIsRefused(int steps, double shift, double sigmaMax) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => WholeTimestepFlowSchedule.Build(steps, shift, sigmaMax));
}
