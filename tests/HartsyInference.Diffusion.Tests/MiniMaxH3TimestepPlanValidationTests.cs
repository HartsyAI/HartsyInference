using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Pins the seam the H3 sampler uses to validate its denoise masks once per generation: validating up front
/// and building each step's plan from the validated masks must give exactly the plan the validating builder gives,
/// and must refuse a bad mask with the same exception.</summary>
public sealed class MiniMaxH3TimestepPlanValidationTests
{
    private static MiniMaxH3PackedLayout Layout() => new(7, 2, 4, 6, 3);

    private static int TargetRows(MiniMaxH3PackedLayout layout, MiniMaxH3SegmentKind kind) =>
        layout.Segments.Single(s => s.Kind == kind) is { } segment ? segment.Stop - segment.Start : 0;

    private static float[] Ramp(int count) =>
        Enumerable.Range(0, count).Select(i => count == 1 ? 0.5f : i / (count - 1f)).ToArray();

    [Theory]
    [InlineData(0f, 0f)]
    [InlineData(0.4f, 0.7f)]
    [InlineData(0.95f, 0.2f)]
    public void ValidatedPath_MatchesTheValidatingBuilder(float tVideo, float tAudio)
    {
        MiniMaxH3PackedLayout layout = Layout();
        float[] videoMask = Ramp(TargetRows(layout, MiniMaxH3SegmentKind.Video));
        float[] whiteAudio = Enumerable.Repeat(1f, TargetRows(layout, MiniMaxH3SegmentKind.Audio)).ToArray();

        MiniMaxH3TimestepPlan expected = MiniMaxH3Conditioning.BuildMaskedTimestepRows(layout, tVideo, tAudio,
            MiniMaxH3Schedule.VisualCondTimestep, MiniMaxH3Schedule.AudioCondTimestep, videoMask, whiteAudio);
        (IReadOnlyList<float>? video, IReadOnlyList<float>? audio) =
            MiniMaxH3Conditioning.ValidateTargetMasks(layout, videoMask, whiteAudio);
        MiniMaxH3TimestepPlan actual = MiniMaxH3Conditioning.BuildValidatedTimestepRows(layout, tVideo, tAudio,
            MiniMaxH3Schedule.VisualCondTimestep, MiniMaxH3Schedule.AudioCondTimestep, video, audio);

        Assert.Null(audio);
        Assert.Equal(expected.Timesteps, actual.Timesteps);
        Assert.Equal(expected.RowOf.OrderBy(p => p.Key), actual.RowOf.OrderBy(p => p.Key));
        Assert.Equal(expected.VideoRowOf, actual.VideoRowOf);
        Assert.Equal(expected.AudioRowOf, actual.AudioRowOf);
    }

    [Fact]
    public void ValidateTargetMasks_RefusesAWrongRowCountLikeTheBuilder()
    {
        MiniMaxH3PackedLayout layout = Layout();
        float[] shortMask = Ramp(TargetRows(layout, MiniMaxH3SegmentKind.Video) - 1);

        ArgumentException expected = Assert.Throws<ArgumentException>(() =>
            MiniMaxH3Conditioning.BuildMaskedTimestepRows(layout, 0.5f, 0.5f, MiniMaxH3Schedule.VisualCondTimestep,
                MiniMaxH3Schedule.AudioCondTimestep, shortMask, null));
        ArgumentException actual = Assert.Throws<ArgumentException>(() =>
            MiniMaxH3Conditioning.ValidateTargetMasks(layout, shortMask, null));

        Assert.Equal(expected.Message, actual.Message);
        Assert.Equal("videoMaskRows", actual.ParamName);
    }
}
