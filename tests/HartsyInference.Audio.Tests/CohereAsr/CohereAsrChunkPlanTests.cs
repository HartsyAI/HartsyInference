using HartsyInference.Audio.Models.CohereAsr;
using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Where the model cuts a clip into chunks: the plan that decides whether a known text fits one chunk, with no weights.</summary>
public sealed class CohereAsrChunkPlanTests
{
    private static CohereAsrConfig Config => CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny"));

    private static float[] Noise(double seconds)
    {
        Random random = new(7);
        float[] audio = new float[(int)(seconds * CohereAsrConfig.SampleRate)];
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = (float)(random.NextDouble() * 0.2 - 0.1);
        }
        return audio;
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(30.0)]
    [InlineData(32.0)]   // past the 30 s a plain decode takes whole, still one chunk of the reference's processor
    [InlineData(35.0)]
    public void ClipsUpToTheClipLimit_AreOneChunk(double seconds)
    {
        float[] audio = Noise(seconds);

        IReadOnlyList<(int Start, int End)> chunks = CohereAsrModel.PlanChunks(Config, audio);

        Assert.Equal([(0, audio.Length)], chunks);
    }

    [Fact]
    public void LongerClips_AreCutIntoChunksOfAtMostTheClipLimit_CoveringTheWholeClip()
    {
        float[] audio = Noise(80.0);

        IReadOnlyList<(int Start, int End)> chunks = CohereAsrModel.PlanChunks(Config, audio);

        Assert.True(chunks.Count >= 3, $"{chunks.Count} chunks");
        Assert.Equal(0, chunks[0].Start);
        Assert.Equal(audio.Length, chunks[^1].End);
        for (int i = 0; i < chunks.Count; i++)
        {
            Assert.True(chunks[i].End - chunks[i].Start <= 35 * CohereAsrConfig.SampleRate);
            if (i > 0)
            {
                Assert.Equal(chunks[i - 1].End, chunks[i].Start);
            }
        }
    }
}
