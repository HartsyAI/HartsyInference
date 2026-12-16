using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The captured decode step against the eager one at the real shapes (<see cref="Qwen4RealShapeModel"/>, three Gated DeltaNet layers and
/// one attention layer, the file's weight types, experts resident): the same weights and prompt give the same hidden rows bit for bit, step by
/// step, because the graph replays the eager step's kernels; across the selection budget the steps fall back to eager and still agree.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4StepGraphCudaTests
{
    [CudaFact]
    public void GraphSteps_MatchEagerSteps_BitForBit() => AssertGraphMatchesEager(budget: 0, prompt: 12, steps: 10, expectReplays: true);

    // Budget 16 with groups of 4: from position 20 on the attention selects on the host, so the graph stops and the step runs eagerly.
    [CudaFact]
    public void GraphSteps_AcrossTheBudget_MatchEagerSteps() => AssertGraphMatchesEager(budget: 16, prompt: 10, steps: 16, expectReplays: true);

    // The n-gram layer at layer 1, as in the real model: on the device it joins the captured step, so one graph covers every layer.
    [CudaFact]
    public void GraphSteps_WithTheNgramLayerOnTheDevice_MatchEagerSteps_BitForBit() =>
        AssertGraphMatchesEager(budget: 0, prompt: 12, steps: 10, expectReplays: true, pleLayer: 1);

    // A prompt whose middle rows share positions, as an image's do: its text steps then rotate behind their row index (PositionDelta).
    // The captured steps must give the eager steps' bits, and the device route must agree with the host-position route those steps took
    // before (a step whose caller spells out its positions still takes it); only the decode attention kernel differs between the two.
    [CudaFact]
    public void GraphSteps_AfterAnImageOffset_MatchEagerSteps_AndTheHostPositionRoute()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 8;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model host = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(6);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        // Rows 3..8 take one position (a 6-patch image collapsed to one step), so the text after it runs 5 positions behind its row.
        int[] Positions(int count)
        {
            int[] p = new int[3 * count];
            for (int t = 0; t < count; t++)
            {
                int pos = t < 3 ? t : t <= 8 ? 3 : t - 5;
                p[t] = p[count + t] = p[2 * count + t] = pos;
            }
            return p;
        }
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState(), sh = host.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null, positions: Positions(prompt)),
            graphed.Advance(sg, ids[..prompt], null, positions: Positions(prompt)));
        host.Advance(sh, ids[..prompt], null, positions: Positions(prompt));
        int d = eager.Config.HiddenSize;
        float worst = 0;
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
            float[] reference = host.Advance(sh, [ids[t]], null, positions: [t - 5, t - 5, t - 5]);
            for (int c = 0; c < d; c++) worst = MathF.Max(worst, MathF.Abs(want[c] - reference[c]));
        }
        Assert.True(graphed.StepGraphReplays > 0, "no step replayed from a graph");
        Assert.Equal(0, graphed.StepGraphStats.PositionOffsetSteps);
        Assert.True(host.StepGraphStats.PositionOffsetSteps == 0 && eager.StepGraphStats.EagerSteps >= steps, "the routes were not the ones compared");
        // The attention kernels agree within 2e-5 per output (Qwen4DeviceDecodeAttentionCudaTests); four layers deep, 1e-4.
        Assert.True(worst <= 1e-4f, $"the device route differs from the host-position route by {worst}");
    }

    // A follow-up turn that goes back to a mark (Qwen4SsmModel's prefix reuse): the mark is taken between the prompt's two passes, the reply's
    // steps capture and replay, then the state goes back to the mark, takes the prompt's last rows again and steps on. The restored Gated
    // DeltaNet state must land in the buffers the captured graph reads: each step after the roll-back gives the eager steps' bits, and at
    // least one of them replays. With the n-gram layer on the device, its ring reloads from the restored window in place as well.
    [CudaFact]
    public void GraphSteps_AfterARollBackToAMark_MatchEagerSteps_BitForBit()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, lead = 4, steps = 6;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true, pleLayer: 1);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true, pleLayer: 1);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(9);
        int[] ids = new int[prompt + 2 * steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..(prompt - lead)], null), graphed.Advance(sg, ids[..(prompt - lead)], null));
        using Qwen4Model.StateMark markE = eager.Mark(se), markG = graphed.Mark(sg);
        Assert.Equal(eager.Advance(se, ids[(prompt - lead)..prompt], null), graphed.Advance(sg, ids[(prompt - lead)..prompt], null));
        for (int t = prompt; t < prompt + steps; t++)
            Assert.True(eager.Advance(se, [ids[t]], null).AsSpan().SequenceEqual(graphed.Advance(sg, [ids[t]], null)), $"first turn, position {t}");
        Assert.True(graphed.StepGraphReplays > 0, "the first turn's steps did not replay; the case is not exercised");

        Assert.True(eager.TryRollBack(se, markE));
        Assert.True(graphed.TryRollBack(sg, markG));
        long replays = graphed.StepGraphReplays;
        Assert.Equal(eager.Advance(se, ids[(prompt - lead)..prompt], null), graphed.Advance(sg, ids[(prompt - lead)..prompt], null));
        for (int t = prompt + steps; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"after the roll-back, the step at position {sg.Length - 1} differs between the graph and the eager step");
        }
        Assert.True(graphed.StepGraphReplays > replays, "no step after the roll-back replayed a graph");
        Assert.True(graphed.DeviceNgramSteps > 0, "the n-gram layer did not run on the device");
    }

    // A setting the captured kernels depend on changes between two steps: numerics.ssmScanStaged=false moves the fused Gated DeltaNet step
    // to the composed ops on the row-per-warp scan, whose sums differ from the staged scan's (SsmGatedDeltaStepRowWarpGpuTests). The graph
    // captured under the old value must not replay: the segment warms up on the new kernels and captures again, and every step gives the
    // eager steps' bits under the new value.
    // The collection runs alone, so the process-wide knob reaches no other test.
    [CudaFact]
    public void GraphSteps_AfterASettingChanges_CaptureAgain_AndMatchEagerSteps_BitForBit()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 6;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(11);
        int[] ids = new int[prompt + 2 * steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < prompt + steps; t++)
            Assert.True(eager.Advance(se, [ids[t]], null).AsSpan().SequenceEqual(graphed.Advance(sg, [ids[t]], null)), $"before the change, position {t}");
        Assert.True(graphed.StepGraphReplays > 0, "no step replayed before the change; the case is not exercised");
        long captures = graphed.StepGraphStats.Captures, replays = graphed.StepGraphReplays;
        try
        {
            KnobStore.Set(EngineKnobs.SsmScanStaged, false);
            for (int t = prompt + steps; t < ids.Length; t++)
            {
                float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
                Assert.True(want.AsSpan().SequenceEqual(got), $"after the change, the step at position {t} differs between the graph and the eager step");
            }
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.SsmScanStaged);
        }
        Assert.True(graphed.StepGraphStats.Captures > captures, "the change did not capture the step again");
        Assert.True(graphed.StepGraphReplays > replays, "no step after the change replayed a graph");
    }

    // A state given up releases the step graphs captured against it (Qwen4SsmModel replaces its state on a reset, a new conversation or a
    // faulted forward), so their graph-owned buffers are free before the next state is sized; a release for another state keeps them. A
    // state that steps on after its graphs went warms up, captures again and still gives the eager steps' bits.
    [CudaFact]
    public void GraphSteps_ReleasedForTheirState_CaptureAgain_AndMatchEagerSteps_BitForBit()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 6;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(13);
        int[] ids = new int[prompt + 2 * steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState(), other = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < prompt + steps; t++)
            Assert.True(eager.Advance(se, [ids[t]], null).AsSpan().SequenceEqual(graphed.Advance(sg, [ids[t]], null)), $"before the release, position {t}");
        int captured = graphed.CapturedStepSegments;
        Assert.True(captured > 0, "no segment holds a graph; the case is not exercised");

        graphed.ReleaseStepGraphs(other);
        Assert.Equal(captured, graphed.CapturedStepSegments);
        graphed.ReleaseStepGraphs(sg);
        Assert.Equal(0, graphed.CapturedStepSegments);

        long captures = graphed.StepGraphStats.Captures;
        for (int t = prompt + steps; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"after the release, the step at position {t} differs between the graph and the eager step");
        }
        Assert.True(graphed.StepGraphStats.Captures > captures, "the released segments did not capture again");
    }

    // Budget 16 with the prompt past it: every decode step selects on the device. The captured steps must give the eager steps' bits
    // across group completions (each completed group is pooled by the step that completes it), replay from graphs from the second step on,
    // and agree with the multi-row selection route those steps took before.
    [CudaFact]
    public void GraphSteps_PastTheBudget_ReplayAndMatchEagerSteps_AndTheMultiRowRoute()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 30, steps = 14;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        using Qwen4Model multiRow = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        multiRow.UseStepGraph = false;
        multiRow.DeviceSelectionStep = false;
        Random rng = new(8);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState(), sm = multiRow.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        multiRow.Advance(sm, ids[..prompt], null);
        float worst = 0;
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null), reference = multiRow.Advance(sm, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
            for (int c = 0; c < want.Length; c++) worst = MathF.Max(worst, MathF.Abs(want[c] - reference[c]));
        }
        Assert.True(eager.DeviceSelectionSteps >= steps && multiRow.DeviceSelectionSteps == 0, "the routes were not the ones compared");
        Assert.True(graphed.StepGraphStats.GraphSteps >= steps - 1, $"only {graphed.StepGraphStats.GraphSteps} of {steps} steps ran wholly from graphs");
        // The paged decode splits its work by the bound rather than the length, so the sums differ in order: the attention tolerance, four layers deep.
        Assert.True(worst <= 1e-4f, $"the device selection step differs from the multi-row route by {worst}");
    }

    // A one-row call that skips the step's position preparation (the per-layer streams diagnostic) after device-position steps: its attention
    // must not read the previous step's position from the device buffer. It agrees with the host-position route at that row within the bound
    // of the routes' attention kernels (1e-4 over four layers, as above), and so does the step after it.
    [CudaFact]
    public void AnUnpreparedOneRowCall_AfterDeviceSteps_TakesTheHostPositionRoute()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 3;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model device = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model host = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        device.UseStepGraph = false;
        host.UseStepGraph = false;
        Random rng = new(21);
        int[] ids = new int[prompt + steps + 2];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(device.Config.VocabSize);
        using Qwen4DecodeState sd = device.NewState(), sh = host.NewState();
        device.Advance(sd, ids[..prompt], null);
        host.Advance(sh, ids[..prompt], null);
        int t = prompt;
        for (; t < prompt + steps; t++)
        {
            device.Advance(sd, [ids[t]], null);
            host.Advance(sh, [ids[t]], null, positions: [t, t, t]);
        }
        float[] unprepared = device.Advance(sd, [ids[t]], []), reference = host.Advance(sh, [ids[t]], null, positions: [t, t, t]);
        AssertWithin(reference, unprepared, 1e-4f, $"the unprepared call at row {t}");
        t++;
        AssertWithin(host.Advance(sh, [ids[t]], null, positions: [t, t, t]), device.Advance(sd, [ids[t]], null), 1e-4f,
            $"the step after it, row {t}");
    }

    // Budget 16, the prompt below it: decode crosses it with graphs on (the go-live step and the selected steps after it), then the state
    // rolls back to a mark past the budget and decodes again. Every step gives the eager model's bits, steps past the go-live replay from
    // graphs, and the selected steps stay within the attention tolerance of the multi-row route.
    [CudaFact]
    public void GraphSteps_AcrossTheBudget_AndAfterARollBack_ReplayAndMatchEager()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 10, steps = 16, markAt = 20;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        using Qwen4Model multiRow = Qwen4RealShapeModel.Build(backend, layers, budget: 16, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        multiRow.UseStepGraph = false;
        multiRow.DeviceSelectionStep = false;
        Random rng = new(31);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState(), sm = multiRow.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        multiRow.Advance(sm, ids[..prompt], null);
        Qwen4Model.StateMark? me = null, mg = null, mm = null;
        long graphStepsAtGoLive = -1;
        for (int t = prompt; t < ids.Length; t++)
        {
            if (t == markAt) (me, mg, mm) = (eager.Mark(se), graphed.Mark(sg), multiRow.Mark(sm));
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
            AssertWithin(multiRow.Advance(sm, [ids[t]], null), want, 1e-4f, $"the selected step at position {t} against the multi-row route");
            if (graphStepsAtGoLive < 0 && eager.DeviceSelectionSteps > 0) graphStepsAtGoLive = graphed.StepGraphStats.GraphSteps;
        }
        Assert.True(graphStepsAtGoLive >= 0, "no step selected on the device");
        Assert.True(graphed.StepGraphStats.GraphSteps > graphStepsAtGoLive + 2, "the steps past the go-live did not replay from graphs");
        Assert.True(eager.TryRollBack(se, me!) && graphed.TryRollBack(sg, mg!) && multiRow.TryRollBack(sm, mm!), "a roll-back was refused");
        long beforeAgain = graphed.StepGraphStats.GraphSteps;
        for (int t = markAt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"after the roll-back, the step at position {t} differs between the graph and the eager step");
            AssertWithin(multiRow.Advance(sm, [ids[t]], null), want, 1e-4f, $"after the roll-back, the step at position {t} against the multi-row route");
        }
        Assert.True(graphed.StepGraphStats.GraphSteps > beforeAgain, "no step replayed after the roll-back");
    }

    // The real model's selection geometry (budget 2,048 in groups of 4: 512 kept groups and the own group). The paged decode splits its work
    // by the bound, not the length, so its sums run in another order than the multi-row route's on steps whose own group is not full; the
    // difference must stay within the attention tolerance over four layers. The worst difference is written to the test output.
    [CudaFact]
    [Trait("Category", "GpuIntegration")]
    public void SelectedSteps_AtTheRealSelectionGeometry_StayWithinTheToleranceOfTheMultiRowRoute()
    {
        bool[] layers = [true, true, true, false];
        const int budget = 2048, prompt = 2060, steps = 9;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model device = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true);
        using Qwen4Model multiRow = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true);
        Assert.Equal(4, device.Config.IndexerCompressRatio);
        device.UseStepGraph = false;
        multiRow.UseStepGraph = false;
        multiRow.DeviceSelectionStep = false;
        Random rng = new(41);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(device.Config.VocabSize);
        using Qwen4DecodeState sd = device.NewState(), sm = multiRow.NewState();
        Assert.Equal(device.Advance(sd, ids[..prompt], null), multiRow.Advance(sm, ids[..prompt], null));
        float worst = 0;
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = multiRow.Advance(sm, [ids[t]], null), got = device.Advance(sd, [ids[t]], null);
            for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(device.DeviceSelectionSteps >= steps && multiRow.DeviceSelectionSteps == 0, "the routes were not the ones compared");
        Console.WriteLine($"selected steps at 512 kept groups of 4: worst difference from the multi-row route {worst}");
        Assert.True(worst <= 1e-4f, $"the device selection step differs from the multi-row route by {worst}");
    }

    private static void AssertWithin(float[] want, float[] got, float bound, string what)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        Assert.True(worst <= bound, $"{what} differs by {worst}");
    }

    // Three captures in a row run out of device memory (injected at the end of the real capture, after the step's work was recorded, so the
    // capture appended attention rows that must be taken back): each runs its step eagerly, releases the captured segments and backs off
    // (16, 32, then 64 steps), and none counts against the failure budget, so the graphs are still on afterwards: a later capture succeeds
    // and replays. Every step, the failed captures' included, gives the eager steps' bits, which a row left behind would break.
    [CudaFact]
    public void GraphSteps_WhoseCaptureRunsOutOfMemory_RunEagerly_BackOff_AndCaptureAgain()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, faults = StepGraphFailureBudget.MaxFailures;
        int steps = 2 + 16 + 32 + 64 + 6;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        (IBackend wrapped, OutOfMemoryCaptureStandIn capture) = OutOfMemoryCaptureStandIn.Over(backend);
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(wrapped, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        capture.FaultsLeft = faults;
        capture.AfterWork = true;
        Random rng = new(15);
        int[] ids = new int[prompt + steps + 16];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
        }
        Assert.Equal(faults, capture.Faults);
        Assert.Equal(faults, graphed.StepGraphStats.OutOfMemoryBackoffs);
        Assert.True(graphed.StepGraphStats.Captures > 0, "no capture succeeded after the back-offs");
        Assert.True(graphed.StepGraphStats.GraphSteps > 0, "no step ran from graphs after the back-offs: the graphs were turned off");
    }

    // Two segments (the n-gram layer on the host splits the step at layer 1). The second runs out of memory whenever the first holds a graph,
    // and the first always captures: the second's back-off must still grow (16, 32, 64: its out-of-memory captures at steps 2, 19 and 52,
    // then 117, four in 125 steps), not restart at 16 each time the first captures again (seven in 125 steps). Every step gives the bits of
    // the same graph path with no fault (the reference): a segment run eagerly gives its graph's bits.
    [CudaFact]
    public void TwoSegments_TheOneThatRunsOutOfMemory_BacksOffLongerEachTime_WhileTheOtherCaptures()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 125;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        (IBackend wrapped, OutOfMemoryCaptureStandIn capture) = OutOfMemoryCaptureStandIn.Over(backend);
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true, pleLayer: 1);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(wrapped, layers, fileTypes: true, pleLayer: 1);
        eager.UseStepGraph = true;
        graphed.UseStepGraph = true;
        eager.DeviceNgram = false;
        graphed.DeviceNgram = false;
        capture.FailWhen = () => graphed.CapturedStepSegments > 0;
        capture.AfterWork = true;
        Random rng = new(23);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
        }
        Assert.True(graphed.StepGraphReplays > 0, "the first segment never replayed; the case is not exercised");
        Assert.Equal(capture.Faults, graphed.StepGraphStats.OutOfMemoryBackoffs);
        Assert.InRange(graphed.StepGraphStats.OutOfMemoryBackoffs, 3, 4);
    }

    // A real squeeze: after the graphs are released, the arena asked for is larger than the device has left, the released graphs' memory is
    // trimmed and the device is filled with ballast. The capture that follows records its own allocations and runs out of real device memory
    // (at its instantiation or first launch); that step runs eagerly with the eager steps' bits and counts no refused capture. Once the
    // ballast goes and the back-off ends, a segment captures and replays again.
    [CudaFact(exclusiveRefusingGpu: true)]
    [Trait("Category", "Slow")]
    public void GraphSteps_UnderARealMemorySqueeze_RunEagerly_AndCaptureAgainAfterIt()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, squeezed = 6, after = 2 + 16 + 32 + 8;
        const long slackBytes = 2L << 20;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(27);
        int[] ids = new int[prompt + 5 + squeezed + after];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        int t = prompt;
        void Step()
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
            t++;
        }
        for (int i = 0; i < 4; i++) Step();
        Assert.True(graphed.StepGraphReplays > 0, "no step replayed before the squeeze; the case is not exercised");
        graphed.ReleaseStepGraphs(sg);
        // The warm-up step after the release, before the squeeze: the next step captures.
        Step();
        List<ulong> ballast = [];
        long freeUnderSqueeze = -1;
        try
        {
            ((IBackend)backend).Sync();
            // An arena larger than what is left fails for real (the capture then records its own allocations), and the graph memory the
            // released graphs held goes back to the driver, so the capture's instantiation or launch has to find fresh memory under the
            // squeeze. The eager steps keep the stream pool's blocks from the warm-up.
            KnobStore.Set(EngineKnobs.GraphArenaMb, 2048);
            CudaDriverApi.cuDeviceGraphMemTrim(0).ThrowOnError();
            foreach (nuint chunk in new nuint[] { 256u << 20, 16u << 20, 1u << 20 })
            {
                while (CudaDriverApi.cuMemGetInfo(out nuint free, out _) == 0 && (long)free - (long)chunk > slackBytes
                    && CudaDriverApi.cuMemAlloc(out ulong p, chunk) == 0)
                    ballast.Add(p);
            }
            CudaDriverApi.cuMemGetInfo(out nuint left, out _).ThrowOnError();
            freeUnderSqueeze = (long)left >> 20;
            for (int i = 0; i < squeezed; i++) Step();
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.GraphArenaMb);
            foreach (ulong p in ballast) CudaDriverApi.cuMemFree(p);
        }
        Assert.True(graphed.StepGraphStats.OutOfMemoryBackoffs > 0,
            $"no capture ran out of memory under the squeeze ({ballast.Count} ballast blocks, {freeUnderSqueeze} MiB free); "
            + "the case is not exercised");
        long replays = graphed.StepGraphReplays;
        for (int i = 0; i < after; i++) Step();
        Assert.True(graphed.StepGraphReplays > replays, "no step replayed after the squeeze: the graphs were turned off");
    }

    // Conversation after conversation on one model, each capturing and replaying its segments and releasing them with its state: the backend
    // ends each one holding the activations and cached buffers it held after the first, no arena record, and the same pool and device bytes.
    // Tolerance, fixed before the run: the counts exactly, pool use within 2 MiB, pool reservation and device free bytes within 8 MiB over
    // eight conversations (one leaked segment arena is 32 MiB).
    [CudaFact]
    public void GraphSteps_OverManyConversations_LeaveNoArenaBindingsOrPoolBytesBehind()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 6, conversations = 8;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true, pleLayer: 1);
        graphed.UseStepGraph = true;
        GpuTransferHelper.State state = backend.TransferState;
        void Conversation(int seed)
        {
            Random rng = new(seed);
            int[] ids = new int[prompt + steps];
            for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(graphed.Config.VocabSize);
            using Qwen4DecodeState st = graphed.NewState();
            graphed.Advance(st, ids[..prompt], null);
            for (int t = prompt; t < ids.Length; t++) graphed.Advance(st, [ids[t]], null);
            graphed.ReleaseStepGraphs(st);
        }

        Conversation(100);
        backend.Sync();
        int activations = state.ActivationCount, cached = state.CachedBufferCount;
        DeviceMemoryUsage before = backend.GetDeviceMemoryUsage();
        long replays = graphed.StepGraphReplays;
        for (int c = 1; c <= conversations; c++) Conversation(100 + c);
        backend.Sync();
        DeviceMemoryUsage after = backend.GetDeviceMemoryUsage();

        Assert.True(graphed.StepGraphReplays > replays, "no conversation replayed a graph; the case is not exercised");
        Assert.Equal(0, graphed.CapturedStepSegments);
        Assert.Empty(state.LiveArenas);
        Assert.Empty(state.ArenaBuffers);
        Assert.Equal(activations, state.ActivationCount);
        Assert.Equal(cached, state.CachedBufferCount);
        Assert.True(after.PoolUsedBytes - before.PoolUsedBytes < 2L << 20,
            $"the pool uses {(after.PoolUsedBytes - before.PoolUsedBytes) >> 10} KiB more after {conversations} conversations");
        Assert.True(after.PoolReservedBytes - before.PoolReservedBytes < 8L << 20,
            $"the pool reserves {(after.PoolReservedBytes - before.PoolReservedBytes) >> 20} MiB more after {conversations} conversations");
        Assert.True(before.FreeBytes - after.FreeBytes < 8L << 20,
            $"the device has {(before.FreeBytes - after.FreeBytes) >> 20} MiB less free after {conversations} conversations");
    }

    private static void AssertGraphMatchesEager(int budget, int prompt, int steps, bool expectReplays, int pleLayer = -1)
    {
        bool[] layers = [true, true, true, false];
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true, pleLayer: pleLayer);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true, pleLayer: pleLayer);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(4);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
        }
        if (expectReplays) Assert.True(graphed.StepGraphReplays > 0, "no step replayed from a graph");
        if (pleLayer >= 0)
        {
            Assert.True(graphed.DeviceNgramSteps > 0 && eager.DeviceNgramSteps > 0, "the n-gram layer did not run on the device");
            Assert.True(graphed.StepGraphStats.GraphSteps > 0, "no step ran wholly from graphs");
        }
    }
}
