using System.Text.Json;
using HartsyInference.Audio.Dsp.Alignment;
using Xunit;

namespace HartsyInference.Audio.Tests.Layers;

/// <summary>The forced aligner against exhaustive enumeration of every CTC path on tiny inputs.</summary>
public sealed class CtcForcedAlignerTests
{
    private const int Classes = 4, Blank = 3;

    [Theory]
    [InlineData(5, new[] { 0, 1 })]
    [InlineData(6, new[] { 0, 0, 1 })]
    [InlineData(7, new[] { 2, 1, 1, 0 })]
    [InlineData(4, new[] { 1, 2 })]
    public void TheAlignedPath_CollapsesToTheTargetsAndScoresTheBestPath(int frames, int[] targets)
    {
        Random random = new(frames * 31 + targets.Length);
        float[] logProbs = new float[frames * Classes];
        for (int t = 0; t < frames; t++)
        {
            double[] raw = Enumerable.Range(0, Classes).Select(_ => random.NextDouble() + 0.05).ToArray();
            double total = raw.Sum();
            for (int c = 0; c < Classes; c++)
            {
                logProbs[t * Classes + c] = (float)Math.Log(raw[c] / total);
            }
        }

        (int[] labels, float[] scores) = CtcForcedAligner.Align(logProbs, frames, Classes, targets, Blank);

        Assert.Equal(targets, Collapse(labels));
        Assert.Equal(BestPathScore(logProbs, frames, targets), scores.Sum(), 4);
    }

    /// <summary>Lattices with exact ties and free frames, aligned by the torchaudio-style kernel written out in <c>official_ref.py</c> (float32, the same
    /// tie rules): labels, scores and merged spans must be identical, not merely equally good.</summary>
    [Fact]
    public void TiesAndFreeFrames_ResolveAsTheTorchaudioKernelDoes()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Conformer", "ctc_cases.json")));
        foreach (JsonElement c in document.RootElement.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            int frames = c.GetProperty("frames").GetInt32(), classes = c.GetProperty("classes").GetInt32(), blank = c.GetProperty("blank").GetInt32();
            int[] targets = [.. c.GetProperty("targets").EnumerateArray().Select(static v => v.GetInt32())];
            float[] logProbs = [.. c.GetProperty("logProbs").EnumerateArray().Select(static v => v.GetSingle())];
            (int[] labels, float[] scores) = CtcForcedAligner.Align(logProbs, frames, classes, targets, blank);
            Assert.True(c.GetProperty("labels").EnumerateArray().Select(static v => v.GetInt32()).SequenceEqual(labels), $"labels of '{name}'");
            float[] expectedScores = [.. c.GetProperty("scores").EnumerateArray().Select(static v => v.GetSingle())];
            for (int t = 0; t < frames; t++)
            {
                Assert.Equal(expectedScores[t], scores[t], 5);
            }
            IReadOnlyList<CtcSpan> spans = CtcForcedAligner.MergeTokens(labels, scores, blank);
            JsonElement[] expectedSpans = [.. c.GetProperty("spans").EnumerateArray()];
            Assert.Equal(expectedSpans.Length, spans.Count);
            for (int i = 0; i < spans.Count; i++)
            {
                Assert.Equal((expectedSpans[i][0].GetInt32(), expectedSpans[i][1].GetInt32(), expectedSpans[i][2].GetInt32()), (spans[i].Label, spans[i].Start, spans[i].End));
                Assert.Equal(expectedSpans[i][3].GetSingle(), spans[i].Score, 5);
            }
        }
    }

    [Fact]
    public void NonFiniteScores_AndAnImpossibleSize_AreRefused()
    {
        float[] good = new float[4 * 3];
        Array.Fill(good, -1.1f);
        float[] nan = (float[])good.Clone();
        nan[5] = float.NaN;
        float[] infinite = (float[])good.Clone();
        infinite[2] = float.NegativeInfinity;
        Assert.Contains("finite", Assert.Throws<ArgumentException>(() => CtcForcedAligner.Align(nan, 4, 3, [1], 0)).Message);
        Assert.Contains("finite", Assert.Throws<ArgumentException>(() => CtcForcedAligner.Align(infinite, 4, 3, [1], 0)).Message);
        // 1,073,741,827 x 4 wraps to exactly 12 as an int, the length of the span below: compared as a long, the mismatch is seen.
        Assert.Throws<ArgumentException>(() => CtcForcedAligner.Align(good, 1_073_741_827, 4, [1], 0));
        // 33,000 frames x 66,001 states is more than int.MaxValue cells: refused by size before anything is allocated.
        float[] big = new float[33_000 * 3];
        Array.Fill(big, -1.1f);
        int[] alternating = new int[33_000];
        for (int i = 0; i < alternating.Length; i++)
        {
            alternating[i] = 1 + i % 2;
        }
        Assert.Contains("too many to align", Assert.Throws<ArgumentException>(() => CtcForcedAligner.Align(big, 33_000, 3, alternating, 0)).Message);
    }

    [Fact]
    public void MergeTokens_KeepsRepeatedLabelsApartOnlyWhenABlankSeparatesThem()
    {
        int[] labels = [3, 0, 0, 3, 0, 1, 1, 3];
        float[] scores = [0f, -1f, -3f, 0f, -2f, -1f, -1f, 0f];

        IReadOnlyList<CtcSpan> spans = CtcForcedAligner.MergeTokens(labels, scores, Blank);

        Assert.Equal([new CtcSpan(0, 1, 3, -2f), new CtcSpan(0, 4, 5, -2f), new CtcSpan(1, 5, 7, -1f)], spans);
    }

    [Fact]
    public void FewerFramesThanLabelsPlusRepeats_IsRefused()
    {
        float[] logProbs = new float[5 * Classes];
        Assert.Equal(4, CtcForcedAligner.RequiredFrames([0, 0, 1]));
        Assert.Equal(6, CtcForcedAligner.RequiredFrames([0, 0, 1, 1]));
        Assert.Throws<ArgumentException>(() => CtcForcedAligner.Align(logProbs, 5, Classes, [0, 0, 1, 1], Blank));
    }

    private static int[] Collapse(int[] labels)
    {
        List<int> collapsed = [];
        int previous = -1;
        foreach (int label in labels)
        {
            if (label != previous && label != Blank)
            {
                collapsed.Add(label);
            }
            previous = label;
        }
        return [.. collapsed];
    }

    private static double BestPathScore(float[] logProbs, int frames, int[] targets)
    {
        double best = double.NegativeInfinity;
        int[] path = new int[frames];
        void Walk(int t, double score)
        {
            if (t == frames)
            {
                if (Collapse(path).SequenceEqual(targets))
                {
                    best = Math.Max(best, score);
                }
                return;
            }
            for (int c = 0; c < Classes; c++)
            {
                path[t] = c;
                Walk(t + 1, score + logProbs[t * Classes + c]);
            }
        }
        Walk(0, 0);
        return best;
    }
}
