using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>An image call (placeholder feature rows and M-RoPE positions) longer than one pass runs as even passes, as a text prefill
/// does, with passes that end inside the image run. Its hidden rows, per-layer streams, the text position it leaves and the decode step
/// after it must match the one-pass run within 1e-3, the tolerance of the text split.</summary>
public sealed class Qwen4ImagePassSplitTests
{
    private const float Tolerance = 1e-3f;

    /// <summary>Outside the fixtures' text ids, inside their 512-token vocabulary.</summary>
    private const int ImageToken = 400;

    private const int PassRows = 7;

    [Theory]
    [InlineData("tiny", false)]
    [InlineData("tiny_ple", false)]
    [InlineData("tiny_sparse", false)]
    [InlineData("tiny_sparse", true)]
    public void Cpu_ImagePrefill_SplitIntoPasses_MatchesOnePass(string fixture, bool hostSelection)
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, fixture);
        int[] text = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        model.HostSelection = hostSelection;
        MRopeImageGrid grid = new(1, 3, 4);
        // 10 text rows, the 12-row image, 30 text rows: passes of seven rows end at rows 14 and 21, inside the image run.
        int[] ids = [.. text[..10], .. Enumerable.Repeat(ImageToken, grid.Tokens), .. text[10..]];
        int[] positions = MRopePositions.Build(ids, ImageToken, [grid], out int nextPosition);
        float[] imageRows = FeatureRows(grid.Tokens * model.Config.HiddenSize);

        Run one = Advance(model, ids, imageRows, positions, text[0]);
        model.MaxPassRows = PassRows;
        Run split = Advance(model, ids, imageRows, positions, text[0]);

        Assert.Equal(1, one.Passes);
        Assert.Equal((ids.Length + PassRows - 1) / PassRows, split.Passes);
        Assert.Equal(nextPosition - ids.Length, one.PositionDelta);
        Assert.Equal(one.PositionDelta, split.PositionDelta);
        AssertClose(one.Hidden, split.Hidden, "hidden rows");
        Assert.Equal(one.Streams.Count, split.Streams.Count);
        for (int i = 0; i < one.Streams.Count; i++) AssertClose(one.Streams[i], split.Streams[i], $"layer {i} stream");
        AssertClose(one.StepLogits, split.StepLogits, "decode step logits after the image");
    }

    /// <summary>Distinct random feature rows, so rows handed to the wrong placeholders, or a missed splice, change the output.</summary>
    private static float[] FeatureRows(int count)
    {
        Random random = new(20261212);
        float[] rows = new float[count];
        for (int i = 0; i < count; i++) rows[i] = (float)(random.NextDouble() * 2 - 1);
        return rows;
    }

    /// <summary>The image call on a fresh state with its streams, then one text step, counting the image call's passes.</summary>
    private static Run Advance(Qwen4Model model, int[] ids, float[] imageRows, int[] positions, int next)
    {
        using Qwen4DecodeState st = model.NewState();
        List<float[]> streams = [];
        long before = model.AdvancePasses;
        float[] hidden = model.Advance(st, ids, streams, ImageToken, imageRows, positions);
        long passes = model.AdvancePasses - before;
        Assert.Equal(ids.Length, st.Length);
        int delta = st.PositionDelta;
        float[] step = model.Project(model.Advance(st, [next], null), 1);
        return new Run(hidden, streams, step, delta, passes);
    }

    private static void AssertClose(float[] want, float[] got, string what)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: value {i} is {got[i]}");
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(worst <= Tolerance, $"{what}: max |split - one pass| = {worst} exceeds {Tolerance}");
    }

    private readonly record struct Run(float[] Hidden, List<float[]> Streams, float[] StepLogits, int PositionDelta, long Passes);
}
