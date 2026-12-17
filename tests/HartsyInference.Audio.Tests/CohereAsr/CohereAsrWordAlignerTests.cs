using HartsyInference.Audio.Dsp.Alignment;
using System.Text.Json;
using HartsyInference.Audio.Models.CohereAsr;
using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The word timing that sits on top of the alignment heads, without any weights: the boundary dynamic program against the upstream function on
/// random scores and anchors (<c>make_boundaries.py</c>, which carries the upstream code), and the CTC step on a hand-made lattice.</summary>
public sealed class CohereAsrWordAlignerTests
{
    [Fact]
    public void PlaceBoundaries_MatchesUpstream_OnRandomCases()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "boundaries.json")));
        int infeasible = 0;
        foreach (JsonElement c in document.RootElement.EnumerateArray())
        {
            double[] starts = [.. c.GetProperty("starts").EnumerateArray().Select(static v => v.GetDouble())];
            double[] ends = [.. c.GetProperty("ends").EnumerateArray().Select(static v => v.GetDouble())];
            (double, double)[] anchors = [.. c.GetProperty("anchors").EnumerateArray().Select(static a => (a[0].GetDouble(), a[1].GetDouble()))];
            (int Start, int End)[]? actual = WordBoundaryPlacer.Place(starts, ends, anchors, c.GetProperty("window").GetInt32(),
                c.GetProperty("penalty").GetDouble(), c.GetProperty("minDuration").GetInt32());
            JsonElement placed = c.GetProperty("placed");
            if (placed.ValueKind == JsonValueKind.Null)
            {
                infeasible++;
                Assert.Null(actual);
                continue;
            }
            Assert.NotNull(actual);
            (int, int)[] expected = [.. placed.EnumerateArray().Select(static p => (p[0].GetInt32(), p[1].GetInt32()))];
            Assert.Equal(expected, actual!.Select(static p => (p.Start, p.End)).ToArray());
        }
        Assert.True(infeasible >= 1, "the fixture should hold an infeasible case");
    }

    [Fact]
    public void Align_TimesWordsFromTheirLabelSpans_AndKeepsPunctuationWithTheWordBefore()
    {
        // 3 classes: 0 = blank, 1, 2. Two words: "a" = [1], "b" = [2, 1]. Lattice of 6 encoder frames that says blank 1 1 2 2 1.
        const int classes = 3;
        int[] frameClass = [0, 1, 1, 2, 2, 1];
        float[] logProbabilities = new float[frameClass.Length * classes];
        for (int t = 0; t < frameClass.Length; t++)
        {
            for (int c = 0; c < classes; c++)
            {
                logProbabilities[t * classes + c] = c == frameClass[t] ? -0.01f : -8f;
            }
        }
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny"));
        CohereAsrAlignment aligned = CohereAsrWordAligner.Align([("a", [1]), ("b", [2, 1]), ("!", [])], logProbabilities, frameClass.Length, classes, 0, 48, null, config);
        Assert.Null(aligned.Error);
        Assert.Equal(2, aligned.Words.Count);
        // "a" holds encoder frames 1-2 (spectrogram frames 8-24 at 10 ms), "b" frames 3-5 (24-48).
        Assert.Equal(("a", 0.08, 0.24), (aligned.Words[0].Text, Math.Round(aligned.Words[0].Start, 2), Math.Round(aligned.Words[0].End, 2)));
        // The lone "!" has no labels and no time of its own: it stays with the word before it, so no text is lost.
        Assert.Equal(("b !", 0.24, 0.48), (aligned.Words[1].Text, Math.Round(aligned.Words[1].Start, 2), Math.Round(aligned.Words[1].End, 2)));
    }

    [Fact]
    public void Align_SplitsEachFrameInTwo_WhenTheEncoderFramesAreFewerThanTheLabels()
    {
        // 3 labels on 2 encoder frames: too few frames as they are, enough once each is split in two (fast speech), which halves the step to 4 spectrogram frames.
        const int classes = 4;
        int[] frameClass = [1, 2];
        float[] logProbabilities = new float[frameClass.Length * classes];
        for (int t = 0; t < frameClass.Length; t++)
        {
            for (int c = 0; c < classes; c++)
            {
                logProbabilities[t * classes + c] = c == frameClass[t] ? -0.01f : -8f;
            }
        }
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny"));
        Assert.Equal(8, config.SubsamplingFactor);

        CohereAsrAlignment aligned = CohereAsrWordAligner.Align([("a", [1]), ("bc", [2, 3])], logProbabilities, frameClass.Length, classes, 0, 16, null, config);

        Assert.Null(aligned.Error);
        Assert.Equal(2, aligned.Words.Count);
        // Whole steps of 4 spectrogram frames (0.04 s).
        foreach (CohereAsrWord word in aligned.Words)
        {
            Assert.Equal(0.0, Math.Abs(word.Start / 0.04 - Math.Round(word.Start / 0.04)), 6);
            Assert.Equal(0.0, Math.Abs(word.End / 0.04 - Math.Round(word.End / 0.04)), 6);
        }
        Assert.True(aligned.Words[0].End <= aligned.Words[1].Start + 1e-9);
        Assert.True(aligned.Words[1].End <= 0.16 + 1e-9);

        // One more label than the split frames can hold is still refused.
        CohereAsrAlignment refused = CohereAsrWordAligner.Align([("a", [1]), ("bcde", [2, 3, 1, 2, 3])], logProbabilities, frameClass.Length, classes, 0, 16, null, config);
        Assert.NotNull(refused.Error);
        Assert.Equal(2, refused.Unaligned.Count);
    }

    [Fact]
    public void AttachUnlabelled_JoinsPunctuationToTheWordBefore_OrAfterIfItComesFirst()
    {
        IReadOnlyList<(string Word, int[] Labels)> spaced = CohereAsrWordAligner.AttachUnlabelled([("¿", []), ("qué", [1]), ("?", []), ("sí", [2]), ("!", []), ("?", [])], " ");
        Assert.Equal(["¿ qué ?", "sí ! ?"], spaced.Select(static w => w.Word));
        IReadOnlyList<(string Word, int[] Labels)> unspaced = CohereAsrWordAligner.AttachUnlabelled([("今", [1]), ("日", [2]), ("、", []), ("は", [3]), ("。", [])], string.Empty);
        Assert.Equal(["今", "日、", "は。"], unspaced.Select(static w => w.Word));
        // Text of punctuation alone is left as it is, and so is text with no punctuation.
        Assert.Equal(["?", "!"], CohereAsrWordAligner.AttachUnlabelled([("?", []), ("!", [])], " ").Select(static w => w.Word));
        Assert.Equal(["a", "b"], CohereAsrWordAligner.AttachUnlabelled([("a", [1]), ("b", [2])], " ").Select(static w => w.Word));
    }

    [Fact]
    public void Align_TooFewFrames_ReportsTheWordsUnaligned()
    {
        const int classes = 3;
        float[] logProbabilities = new float[2 * classes];
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny"));
        CohereAsrAlignment aligned = CohereAsrWordAligner.Align([("a", [1, 1, 2, 2, 1])], logProbabilities, 2, classes, 0, 16, null, config);
        Assert.Empty(aligned.Words);
        Assert.Equal(("a", 0), (aligned.Unaligned[0].Text, aligned.Unaligned[0].Index));
        Assert.Contains("too few", aligned.Error);
    }
}
