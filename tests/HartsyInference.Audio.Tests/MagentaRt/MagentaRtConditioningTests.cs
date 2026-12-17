using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Sampling;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The guidance binning against upstream's float32 <c>_discretize_cfg_token</c> (<c>mlx/export.py:137-164</c>) and the
/// text-to-music input ids of one frame.</summary>
public sealed class MagentaRtConditioningTests
{
    private static readonly MagentaDepthformerConfig Base = MagentaDepthformerConfig.Base;

    // Expected ids from host numpy float32 running the export's formula, half-to-even at the exact halves (1.5, 3.9, 0.05,
    // 0.15, 0.25, 1.95); no C# produced them.
    [Theory]
    [InlineData(1.4f, 18)]
    [InlineData(-5f, 6)]
    [InlineData(-1f, 6)]
    [InlineData(-0.9f, 7)]
    [InlineData(-0.89f, 7)]
    [InlineData(0f, 11)]
    [InlineData(1f, 16)]
    [InlineData(1.1f, 16)]
    [InlineData(1.5f, 18)]
    [InlineData(3.9f, 30)]
    [InlineData(4f, 31)]
    [InlineData(4.1f, 31)]
    [InlineData(9f, 31)]
    public void StyleGuidance_BinsAsTheExportedGraph(float scale, int id) =>
        Assert.Equal(id, MagentaRtConditioning.StyleGuidance.Token(scale));

    [Theory]
    [InlineData(0.6f, 12)]
    [InlineData(-1f, 6)]
    [InlineData(0f, 6)]
    [InlineData(0.05f, 6)]
    [InlineData(0.15f, 8)]
    [InlineData(0.25f, 8)]
    [InlineData(1f, 16)]
    [InlineData(1.95f, 26)]
    [InlineData(2f, 26)]
    [InlineData(2.5f, 26)]
    public void AudioGuidance_BinsAsTheExportedGraph(float scale, int id) =>
        Assert.Equal(id, MagentaRtConditioning.AudioGuidance.Token(scale));

    [Theory]
    [InlineData(3.6f, 29)]
    [InlineData(-2f, 6)]
    [InlineData(-1f, 6)]
    [InlineData(0.3f, 12)]
    [InlineData(2f, 21)]
    [InlineData(4f, 31)]
    [InlineData(5f, 31)]
    public void RoleGuidance_BinsAsTheExportedGraph(float scale, int id) =>
        Assert.Equal(id, MagentaRtConditioning.RoleGuidance.Token(scale));

    [Fact]
    public void GuidanceChannels_AreAsWideAsTheBaseModelsVocabularies()
    {
        Assert.Equal([32, 27, 32], new[] { MagentaRtConditioning.StyleGuidance, MagentaRtConditioning.AudioGuidance,
            MagentaRtConditioning.RoleGuidance }.Select(b => b.Vocabulary));
        Assert.Equal(7, MagentaRtConditioning.RoleCount(Base));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GuidanceScaleBins(0, 0.1, 21, 6).Token(float.NaN));
    }

    [Fact]
    public void TextToMusicIds_KeepSixStyleLevelsAndMaskTheAudio()
    {
        int[] style = [660, 1016, 208, 530, 589, 702, 376, 54, 203, 444, 36, 246];
        int[] ids = new int[Base.InputChannels];
        MagentaRtConditioning.Build(Base, style, MagentaRtConditioning.DefaultStyleLevels, null, MagentaRtGuidance.Default, ids);

        int[] expected = [667, 1023, 215, 537, 596, 709, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 18, 12, 29];
        Assert.Equal(expected, ids);
    }

    [Fact]
    public void RoleAndAllLevels_AreOffsetBySeven()
    {
        int[] style = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1023];
        int[] ids = new int[Base.InputChannels];
        MagentaRtConditioning.Build(Base, style, Base.StyleLevels, 6, new MagentaRtGuidance(-1f, 0f, 4f), ids);

        Assert.Equal(style.Select(t => t + 7), ids[..12]);
        Assert.Equal([13, 6, 6, 31], ids[20..]);
    }

    [Fact]
    public void NoStyle_MasksEveryLevelAndShortStylesArePadded()
    {
        int[] ids = new int[Base.InputChannels];
        MagentaRtConditioning.Build(Base, null, Base.StyleLevels, null, MagentaRtGuidance.Default, ids);
        Assert.All(ids[..21], id => Assert.Equal(6, id));

        MagentaRtConditioning.Build(Base, [5, -1, 9], Base.StyleLevels, null, MagentaRtGuidance.Default, ids);
        Assert.Equal([12, 6, 16, 6, 6, 6, 6, 6, 6, 6, 6, 6], ids[..12]);
    }

    [Fact]
    public void OutOfRangeInputs_AreRefused()
    {
        int[] ids = new int[Base.InputChannels];
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            MagentaRtConditioning.Build(Base, [1024], 6, null, MagentaRtGuidance.Default, ids));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            MagentaRtConditioning.Build(Base, null, 6, 7, MagentaRtGuidance.Default, ids));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            MagentaRtConditioning.Build(Base, null, 13, null, MagentaRtGuidance.Default, ids));
        Assert.Throws<ArgumentException>(() =>
            MagentaRtConditioning.Build(Base, new int[13], 6, null, MagentaRtGuidance.Default, ids));
        Assert.Throws<ArgumentException>(() => MagentaRtConditioning.Validate(Base with { RegularVocab = [1031, 14, 32, 32, 27] }));
    }
}
