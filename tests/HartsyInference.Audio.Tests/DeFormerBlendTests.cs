using HartsyInference.Audio.Pipelines;
using Xunit;

namespace HartsyInference.Audio.Tests;

[Trait("Category", "SyntheticSmoke")]
public sealed class DeFormerBlendTests
{
    [Theory]
    [InlineData(3, 0.5, "0")]
    [InlineData(8, 0.5, "0")]
    [InlineData(9, 0.5, "0,1")]
    [InlineData(18, 0.5, "0,4,8,10")]
    [InlineData(20, 0, "0,8,12")]
    public void PreservesCoverageAndFlushesFinalWindow(int length, double overlap, string expected)
    {
        List<int> offsets = [];
        (float[] Left, float[] Right)[] result = DeFormerPipeline.Blend(length, 2, 8, overlap, (start, count) =>
        {
            offsets.Add(start);
            float[] positive = Enumerable.Range(start + 1, count).Select(i => (float)i).ToArray();
            float[] negative = positive.Select(x => -x).ToArray();
            return [(positive, negative), (negative, positive)];
        }, CancellationToken.None);
        Assert.Equal(expected, string.Join(",", offsets));
        Assert.Equal(2, result.Length);
        for (int i = 0; i < length; i++)
        {
            Assert.Equal(i + 1f, result[0].Left[i], 4);
            Assert.Equal(-i - 1f, result[0].Right[i], 4);
            Assert.Equal(result[0].Left[i], result[1].Right[i]);
            Assert.Equal(result[0].Right[i], result[1].Left[i]);
        }
    }

    [Fact]
    public void CancellationDiscardsTheCurrentWindow()
    {
        using CancellationTokenSource cancel = new();
        int calls = 0;
        Assert.Throws<OperationCanceledException>(() => DeFormerPipeline.Blend(32, 1, 8, 0.5, (_, _) =>
        {
            calls++;
            cancel.Cancel();
            return [];
        }, cancel.Token));
        Assert.Equal(1, calls);
    }
}
