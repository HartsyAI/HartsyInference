using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class PhonemeTimingServiceTests
{
    [Fact]
    public void Collapse_KeepsTheFirstWinningFrameAndResetsOnBlank()
    {
        string[] labels = ["<pad>", "<s>", "</s>", "<unk>", "p", "uː"];
        int[] ids = [0, 4, 4, 0, 4, 5, 1, 2, 3, 5];
        float[] logits = new float[ids.Length * labels.Length];
        for (int i = 0; i < ids.Length; i++) logits[i * labels.Length + ids[i]] = 2f;

        PhonemePeak[] peaks = PhonemeTimingService.Collapse(logits, labels);

        Assert.Equal(["p", "p", "uː", "uː"], peaks.Select(peak => peak.Symbol).ToArray());
        Assert.Equal([520, 1480, 1800, 3080], peaks.Select(peak => peak.CenterSample).ToArray());
        Assert.All(peaks, peak => Assert.Equal(1f / (1f + 5f * MathF.Exp(-2f)), peak.Probability, 6));
    }

    [Fact]
    public void Collapse_RefusesNonfiniteValuesEvenOnBlankFrames()
        => Assert.Throws<InvalidOperationException>(() => PhonemeTimingService.Collapse([0f, float.NaN], ["", "p"]));

    [Theory]
    [InlineData(0)]
    [InlineData(399)]
    [InlineData(240001)]
    public void Validate_RefusesLengthsOutsideTheUtteranceWindow(int samples)
        => Assert.Throws<ArgumentOutOfRangeException>(() => PhonemeTimingService.Validate(new float[samples]));

    [Fact]
    public void Validate_AcceptsBothEndpoints()
    {
        PhonemeTimingService.Validate(new float[400]);
        PhonemeTimingService.Validate(new float[240000]);
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(-1.01f)]
    [InlineData(1.01f)]
    public void Validate_RefusesInvalidSamples(float value)
    {
        float[] samples = new float[400];
        samples[^1] = value;
        Assert.Throws<ArgumentException>(() => PhonemeTimingService.Validate(samples));
    }

    [Fact]
    public void LoadingAnUnrelatedVocabularyFailsBeforeReadingWeights()
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        try
        {
            File.WriteAllText(Path.Combine(root.FullName, "vocab.json"), "{}");
            using CpuBackend backend = new();
            Assert.Throws<InvalidDataException>(() => new PhonemeTimingService(backend, root.FullName));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }
}
