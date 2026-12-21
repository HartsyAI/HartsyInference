using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>The Qwen4 backbone of a Clef-2 release (<see cref="ClefBackbones.ForQwen4"/>) on the tiny Qwen4 checkpoint.</summary>
public sealed class ClefBackbonesTests
{
    private static readonly string ModelDirectory = Path.Combine(HartsyInference.LLM.Tests.Qwen4.Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model");

    /// <summary>A cancel set while the first pass runs stops the call at the next pass boundary (the trunk's cancel, now reachable from a decision), and the next call
    /// on the same model gives the rows of one that was never interrupted.</summary>
    [Fact]
    public void ForwardHiddenStates_CancelledBetweenPasses_StopsThereAndTheNextCallIsUnharmed()
    {
        using CpuBackend backend = new();
        Qwen4Model model = Qwen4Model.LoadMapped(ModelDirectory, backend);
        using IDecisionBackbone backbone = ClefBackbones.ForQwen4(model);
        model.MaxPassRows = 8;
        int[] ids = Enumerable.Range(0, 32).Select(static i => 3 + (i * 7) % 200).ToArray();
        float[] undisturbed = backbone.ForwardHiddenStates(backend, ids, CancellationToken.None);
        using CancellationTokenSource cancel = new();
        List<int> started = [];
        model.PassHookForTest = (pass, _) =>
        {
            started.Add(pass);
            if (pass == 1)
            {
                cancel.Cancel();
            }
        };

        Assert.ThrowsAny<OperationCanceledException>(() => backbone.ForwardHiddenStates(backend, ids, cancel.Token));

        Assert.Equal(new[] { 0, 1 }, started);
        model.PassHookForTest = null;
        Assert.Equal(undisturbed, backbone.ForwardHiddenStates(backend, ids, CancellationToken.None));
    }

    [Fact]
    public void ForwardHiddenStates_AlreadyCancelled_RunsNoPass()
    {
        using CpuBackend backend = new();
        Qwen4Model model = Qwen4Model.LoadMapped(ModelDirectory, backend);
        using IDecisionBackbone backbone = ClefBackbones.ForQwen4(model);
        int passes = 0;
        model.PassHookForTest = (_, _) => passes++;

        Assert.Throws<OperationCanceledException>(() => backbone.ForwardHiddenStates(backend, [3, 4, 5], new CancellationToken(true)));

        Assert.Equal(0, passes);
    }

    /// <summary>The output row is the model's own <c>lm_head</c> row, the table the trunk projects with: row · hidden equals the model's logit.</summary>
    [Fact]
    public void OutputEmbeddingRow_IsTheRowTheTrunkProjectsWith()
    {
        using CpuBackend backend = new();
        Qwen4Model model = Qwen4Model.LoadMapped(ModelDirectory, backend);
        using IDecisionBackbone backbone = ClefBackbones.ForQwen4(model);
        int[] ids = [3, 40, 90, 17];
        float[] hidden = backbone.ForwardHiddenStates(backend, ids, CancellationToken.None);
        int width = backbone.HiddenSize;
        float[] last = hidden[((ids.Length - 1) * width)..];
        float[] logits = model.Project(last, 1);

        for (int token = 0; token < 8; token++)
        {
            float[] row = backbone.OutputEmbeddingRow(token);
            Assert.Equal(width, row.Length);
            double dot = 0;
            for (int c = 0; c < width; c++)
            {
                dot += (double)row[c] * last[c];
            }
            Assert.Equal(logits[token], dot, 3);
        }
    }
}
