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
