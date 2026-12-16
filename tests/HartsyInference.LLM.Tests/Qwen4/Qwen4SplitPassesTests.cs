using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The pass partition of a two-stage split (<c>numerics.qwen4SplitPasses</c>) is a function of the call's length and the placement
/// alone: the pipeline knob never changes it, so the rows, the decode after them, a follow-up turn replayed from a retained mark and an
/// image prefill are the same with the pipeline on and off, and the pass counts follow the real sizing rule (no <c>MaxPassRows</c>
/// override).</summary>
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4SplitPassesTests
{
    private static readonly string Model = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny", "model");

    [Theory]
    [InlineData(1, 2048)]
    [InlineData(1023, 2048)]
    [InlineData(1024, 512)]
    [InlineData(4096, 512)]
    [InlineData(4097, 1024)]
    [InlineData(32768, 1024)]
    public void PassRows_FollowTheCallsLength(int rows, int passRows) => Assert.Equal(passRows, Qwen4Model.PipelinePassRows(rows));

    [Fact]
    public void Partition_IsTheSame_WithThePipelineOnAndOff_AcrossAMarkAndAnImage()
    {
        // 1,300 rows: three passes of 434 under the rule (one pass of 1,300 without it); then a 1,100-row follow-up (three of 367).
        int[] prompt = Ids(1300, 3), suffix = Ids(1100, 5);
        Result on = Run(pipeline: true, splitPasses: true, prompt, suffix);
        Result off = Run(pipeline: false, splitPasses: true, prompt, suffix);
        Assert.Equal(off.Rows, on.Rows);
        Assert.Equal(off.Replayed, on.Replayed);
        Assert.Equal(on.Rows[(1300 * 64)..], on.Replayed);   // the follow-up replayed from the mark is the first run's to the bit
        Assert.Equal(off.Image, on.Image);
        Assert.Equal(3 + 3 + 3, on.Pipelined);                // prompt, follow-up and replay; an image call runs its passes serially
        Assert.Equal(0, off.Pipelined);
        Assert.Equal(9, off.Passes - on.Passes);               // with the pipeline off the same nine passes run through AdvancePass
        Assert.Equal(3, on.Passes);                            // the image call's three passes, in both runs
        Result unsplit = Run(pipeline: true, splitPasses: false, prompt, suffix);
        Assert.Equal(0, unsplit.Pipelined);                   // 1,300 and 1,100 rows are one 2,048-row pass each
    }

    private sealed record Result(float[] Rows, float[] Replayed, float[] Image, long Pipelined, long Passes);

    /// <summary>The prompt, a mark, the follow-up; back to the mark and the follow-up again; then an image call on a fresh state: 1,200 rows
    /// whose every tenth id is the placeholder, its feature rows random.</summary>
    private static Result Run(bool pipeline, bool splitPasses, int[] prompt, int[] suffix)
    {
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, pipeline);
            KnobStore.Set(EngineKnobs.Qwen4SplitPasses, splitPasses);
            using IBackend first = new CpuBackend();
            using IBackend second = new CpuBackend();
            int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(Model, "config.json"))).NumLayers;
            using Qwen4Model model = Qwen4Model.Load(Model,
                new LlmPlacement([new LlmStage(first, 0, layers / 2), new LlmStage(second, layers / 2, layers)]),
                new Qwen4LoadOptions { ResidentWeights = true });
            long pipelinedBefore = model.PipelinedPasses, passesBefore = model.AdvancePasses;
            using Qwen4DecodeState st = model.NewState();
            List<float> rows = [.. model.Advance(st, prompt, null)];
            using Qwen4Model.StateMark mark = model.Mark(st);
            rows.AddRange(model.Advance(st, suffix, null));
            Assert.True(model.TryRollBack(st, mark));
            float[] replayed = model.Advance(st, suffix, null);

            const int imageToken = 7;
            int[] imageIds = Ids(1200, 9);
            for (int i = 0; i < imageIds.Length; i += 10) imageIds[i] = imageToken;
            for (int i = 1; i < imageIds.Length; i += 10) if (imageIds[i] == imageToken) imageIds[i] = imageToken + 1;
            Random rng = new(11);
            float[] features = new float[imageIds.Count(id => id == imageToken) * 64];
            for (int i = 0; i < features.Length; i++) features[i] = (float)(rng.NextDouble() - 0.5);
            using Qwen4DecodeState imageState = model.NewState();
            float[] image = model.Advance(imageState, imageIds, null, imageToken, features);
            return new([.. rows], replayed, image, model.PipelinedPasses - pipelinedBefore, model.AdvancePasses - passesBefore);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
            KnobStore.Clear(EngineKnobs.Qwen4SplitPasses);
        }
    }

    private static int[] Ids(int count, int seed)
    {
        Random rng = new(seed);
        return [.. Enumerable.Range(0, count).Select(_ => 10 + rng.Next(500))];
    }
}
