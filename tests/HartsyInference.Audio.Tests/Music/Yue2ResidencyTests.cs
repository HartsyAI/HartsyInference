using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>Where a YuE2 song's weights, caches and buffers live, run on a tiny model over a CPU backend that writes down every weight upload and free.</summary>
public sealed class Yue2ResidencyTests
{
    /// <summary>Five codec tokens that cannot end early (the minimum equals the budget), no score and no guidance: one acoustic chunk of five frames.</summary>
    private static Yue2Request Request(Yue2Cot cot = Yue2Cot.Off, float cfg = 1f, double seconds = 0.2) => new()
    {
        Style = "pop",
        Lyrics = "la",
        Cot = cot,
        CfgScale = cfg,
        Seed = 5,
        MaxDurationSeconds = seconds,
        OdeSteps = 2,
        AbcSampling = Yue2Sampling.Abc with { MaxTokens = 6, MinTokens = 0 },
        SemanticSampling = Yue2Sampling.Semantic with { MinTokens = Yue2Protocol.TokensForSeconds(seconds) },
    };

    private static HashSet<Tensor> Set(IEnumerable<Tensor> tensors) => new(tensors, ReferenceEqualityComparer.Instance);

    private static string Kinds(ResidencyRecorder recorder) => string.Join(",", recorder.Calls.Select(c => c.Kind));

    private static unsafe bool IsAlive(Tensor tensor)
    {
        try
        {
            return tensor.DataPointer != null;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
    }

    private static void AssertSameSong(Yue2Result expected, Yue2Result actual)
    {
        Assert.NotEmpty(expected.Left);
        Assert.Equal(expected.Left, actual.Left);
        Assert.Equal(expected.Right, actual.Right);
    }

    /// <summary>Samples that differ only by float rounding: a convolution over a different tile length sums in a different order on the host, so the last bits move.</summary>
    private static void AssertSameWithinRounding(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-6f + 1e-5f * MathF.Abs(expected[i]), $"sample {i}: {expected[i]} vs {actual[i]}");
        }
    }

    /// <summary>The song a fresh pipeline writes under <paramref name="mode"/>.</summary>
    private static Yue2Result Song(LowVramMode mode, Yue2Request request, out ResidencyRecorder recorder)
    {
        recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(mode);
        using Yue2Pipeline pipeline = TinyYue2.Pipeline();
        return pipeline.Generate(recorder.Backend, request);
    }

    [Fact]
    public void EachStageEnumeratesEveryTensorItRunsOn()
    {
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();

        // The acoustic stack reads every tensor of its checkpoint, each listed once.
        HashSet<Tensor> acoustic = Set(parts.Acoustic.EnumerateWeights());
        Assert.Equal(parts.AcousticCheckpoint.Count, parts.Acoustic.EnumerateWeights().Count());
        Assert.All(parts.AcousticCheckpoint.Values, tensor => Assert.Contains(tensor, acoustic));

        // The language model reads all of its checkpoint but the embedding table, which is looked up on the host. It also owns the semantic head it slices off the full one,
        // and keeps fused q/k/v and gate/up copies that the canonical set lists instead of the separate tensors.
        HashSet<Tensor> everyAr = Set(parts.Ar.EnumerateWeights());
        foreach ((string key, Tensor tensor) in parts.ArCheckpoint)
        {
            if (key != "model.embed_tokens.weight") Assert.Contains(tensor, everyAr);
        }
        Assert.Equal(parts.Ar.EnumerateWeights().Count(), everyAr.Count);
        HashSet<Tensor> canonical = Set(parts.Ar.EnumerateWeights(includeRedundantSplits: false));
        Assert.True(canonical.IsProperSubsetOf(everyAr));
        Assert.Equal(1, Set(parts.Ar.EnumerateWeights(includeRedundantSplits: false)).Count - Set(parts.Ar.EnumerateWeights(includeFullHead: false, includeRedundantSplits: false)).Count);
    }

    [Fact]
    public void OffMakesNoWeightCallAndReadsNoMemoryAndWritesTheSamePlainSong()
    {
        Yue2Result off = Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder recorder);
        using ResidencyRecorder _ = recorder;

        Assert.Empty(recorder.Calls);
        Assert.Equal(0, recorder.VramReads);
        Assert.NotEmpty(recorder.KvBuffers);
        Yue2Result on = Song(LowVramMode.ForceOn, Request(), out ResidencyRecorder onRecorder);
        using ResidencyRecorder __ = onRecorder;
        AssertSameSong(off, on);
    }

    [Fact]
    public void OffMakesNoWeightCallWhenTheRunFails()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOff);
        using Yue2Pipeline pipeline = TinyYue2.Pipeline();
        recorder.OnLinear = _ => throw new InvalidOperationException("boom");

        Assert.Throws<InvalidOperationException>(() => pipeline.Generate(recorder.Backend, Request()));
        pipeline.Dispose();

        Assert.Empty(recorder.Calls);
        Assert.Equal(0, recorder.VramReads);
    }

    [Theory]
    [InlineData(LowVramMode.ForceOn, 0)]
    [InlineData(LowVramMode.Auto, 1L << 40)]
    public void ARunAfterOneWithLowVramOffFirstFreesEveryStageThatRunLeft(LowVramMode second, long free)
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        recorder.Vram = (free, free);
        Yue2Result off, next;
        using (recorder.Mode(LowVramMode.ForceOff)) off = parts.Pipeline.Generate(recorder.Backend, Request());
        Assert.Empty(recorder.Calls);

        using (recorder.Mode(second)) next = parts.Pipeline.Generate(recorder.Backend, Request());

        AssertSameSong(off, next);
        Assert.Equal(["free", "free", "free"], recorder.Events.Take(3));
        Assert.True(Set(parts.Ar.EnumerateWeights()).SetEquals(recorder.Calls[0].Tensors));
        Assert.True(Set(parts.Acoustic.EnumerateWeights()).SetEquals(recorder.Calls[1].Tensors));
        Assert.True(Set(parts.Vae.EnumerateDecoderWeights()).SetEquals(recorder.Calls[2].Tensors));
        Assert.Equal(second == LowVramMode.ForceOn ? "free,free,free,preload,free,preload,free,preload,free,preload,free" : "free,free,free", Kinds(recorder));
    }

    /// <summary>With every stage resident the decode has the least room. Refused at its smallest part, the song asks for a repeat, and the repeat holds one
    /// stage at a time and finishes.</summary>
    [Fact]
    public void AResidentSongWhoseDecodeIsRefusedAsksForARepeatThatRunsTheStagesOneAtATime()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        recorder.Vram = (1L << 40, 1L << 40);
        using ProbeBackend probe = ProbeBackend.Over(recorder.Backend);
        probe.ForwardMemoryCalls = true;
        LowVramPolicy.SetOverride(probe.Backend, LowVramMode.Auto);
        try
        {
            using Yue2Pipeline pipeline = TinyYue2.Pipeline();
            // Both transformers add, so refusing every op would end the song before its decode; only the decoder convolves.
            Func<string, Tensor, int, bool> onlyTheDecoder = (op, _, _) => op == "Conv1d";
            probe.Refuse = onlyTheDecoder;

            OutOfVramException error = Assert.Throws<OutOfVramException>(() => pipeline.Generate(probe.Backend, Request()));

            Assert.Contains("decode stage", error.Message, StringComparison.Ordinal);
            Assert.False(error.RetryCannotHelp);
            Assert.Equal("free,free,free", Kinds(recorder));

            recorder.Clear();
            probe.Refuse = null;
            Yue2Result repeat = pipeline.Generate(probe.Backend, Request());
            Assert.Equal("preload,free,preload,free,preload,free,preload,free", Kinds(recorder));
            AssertSameSong(Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder plain), repeat);
            plain.Dispose();

            probe.Refuse = onlyTheDecoder;
            Assert.True(Assert.Throws<OutOfVramException>(() => pipeline.Generate(probe.Backend, Request())).RetryCannotHelp);
        }
        finally
        {
            LowVramPolicy.ClearOverride(probe.Backend);
        }
    }

    [Fact]
    public void OnRunsTheStagesOneAtATimeInOrderAndNeverHoldsTheLanguageModelWithTheAcousticStack()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();

        Yue2Result song = parts.Pipeline.Generate(recorder.Backend, Request());

        HashSet<Tensor> ar = Set(parts.Ar.EnumerateWeights(includeFullHead: false, includeRedundantSplits: false)), acoustic = Set(parts.Acoustic.EnumerateWeights()),
            vae = Set(parts.Vae.EnumerateDecoderWeights());
        // The score and the semantic tokens, then the prefill: the language model, which a run that plans no score holds without its full head.
        // Then the acoustic stack for the flow, and the VAE decoder for the waveform.
        Assert.Equal("preload,free,preload,free,preload,free,preload,free", Kinds(recorder));
        HashSet<Tensor>[] expected = [ar, ar, acoustic, vae];
        for (int stage = 0; stage < 4; stage++)
        {
            Assert.True(expected[stage].SetEquals(recorder.Calls[2 * stage].Tensors), $"stage {stage} preloaded the wrong weights");
            Assert.True(expected[stage].SetEquals(recorder.Calls[2 * stage + 1].Tensors), $"stage {stage} freed other weights than it preloaded");
        }
        // At no point do the two big stacks share the device.
        HashSet<Tensor> everyAr = Set(parts.Ar.EnumerateWeights());
        Assert.All(recorder.HeldAfterEachCall, held => Assert.False(held.Overlaps(everyAr) && held.Overlaps(acoustic)));
        Assert.Empty(recorder.Held);

        AssertSameSong(Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder plain), song);
        plain.Dispose();
    }

    [Fact]
    public void TheFullHeadIsUploadedForARunThatPlansAScoreAndForNothingElse()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        HashSet<Tensor> semanticOnly = Set(parts.Ar.EnumerateWeights(includeFullHead: false, includeRedundantSplits: false));
        HashSet<Tensor> withHead = Set(parts.Ar.EnumerateWeights(includeRedundantSplits: false));
        Assert.True(withHead.Count == semanticOnly.Count + 1, "the full head is the one weight the semantic slice makes unnecessary");
        // The one left out is the head the checkpoint supplied, which the transformer keeps as it is for an untied head of any dtype.
        Assert.Same(parts.ArCheckpoint["lm_head.weight"], Assert.Single(withHead.Except(semanticOnly)));

        parts.Pipeline.Generate(recorder.Backend, Request(Yue2Cot.Full));

        // The score and the semantic tokens share one hold, so the head is uploaded once, and the prefill that follows leaves it out.
        Assert.Equal("preload,free,preload,free,preload,free,preload,free", Kinds(recorder));
        Assert.True(withHead.SetEquals(recorder.Calls[0].Tensors));
        Assert.True(semanticOnly.SetEquals(recorder.Calls[2].Tensors));

        recorder.Clear();
        parts.Pipeline.PlanScore(recorder.Backend, Request(Yue2Cot.Full));
        Assert.Equal("preload,free", Kinds(recorder));
        Assert.True(withHead.SetEquals(recorder.Calls[0].Tensors));
    }

    [Fact]
    public void ASecondRequestAfterASequentialOneMatchesAFreshPipeline()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        using Yue2Pipeline reused = TinyYue2.Pipeline();
        reused.Generate(recorder.Backend, Request(seconds: 0.3));
        recorder.Clear();

        Yue2Result again = reused.Generate(recorder.Backend, Request());

        Assert.Equal(8, recorder.Calls.Count);
        Assert.Empty(recorder.Held);
        AssertSameSong(Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder fresh), again);
        fresh.Dispose();
    }

    [Fact]
    public void AWeightFoldedInBeforeLoadingRunsTheSameUnderEveryMode()
    {
        // A LoRA is merged into the checkpoint's tensors before the stacks load them; what the stages enumerate afterwards is the merged set.
        using ResidencyRecorder off = ResidencyRecorder.Create(), on = ResidencyRecorder.Create();
        using IDisposable offScope = off.Mode(LowVramMode.ForceOff), onScope = on.Mode(LowVramMode.ForceOn);
        using TinyYue2.YuePartsOf merged = TinyYue2.Parts(mergedDelta: 0.05f);
        using TinyYue2.YuePartsOf mergedAgain = TinyYue2.Parts(mergedDelta: 0.05f);
        using Yue2Pipeline plain = TinyYue2.Pipeline();

        Yue2Result viaOff = merged.Pipeline.Generate(off.Backend, Request());
        Yue2Result viaOn = mergedAgain.Pipeline.Generate(on.Backend, Request());

        AssertSameSong(viaOff, viaOn);
        Assert.NotEqual(plain.Generate(off.Backend, Request()).Left, viaOff.Left);
        Assert.True(Set(mergedAgain.Acoustic.EnumerateWeights()).SetEquals(on.Calls[4].Tensors));
    }

    [Fact]
    public void AnExceptionInTheFlowFreesTheAcousticWeightsAndTheNextRequestWorks()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        HashSet<Tensor> acoustic = Set(parts.Acoustic.EnumerateWeights());
        recorder.OnLinear = weight =>
        {
            if (acoustic.Contains(weight)) throw new InvalidOperationException("flow failed");
        };

        Assert.Throws<InvalidOperationException>(() => parts.Pipeline.Generate(recorder.Backend, Request()));

        // The stage frees its own weights as it unwinds, and the run then frees every stage once more because the device state after a failure is unknown.
        Assert.Equal("preload,free,preload,free,preload,free,free,free,free", Kinds(recorder));
        Assert.True(acoustic.SetEquals(recorder.Calls[5].Tensors));
        Assert.Empty(recorder.Held);

        recorder.OnLinear = null;
        recorder.Clear();
        Yue2Result next = parts.Pipeline.Generate(recorder.Backend, Request());
        Assert.Equal(8, recorder.Calls.Count);
        AssertSameSong(Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder fresh), next);
        fresh.Dispose();
    }

    [Fact]
    public void ACancelInTheFlowFreesTheAcousticWeightsAndTheNextRequestWorks()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        HashSet<Tensor> acoustic = Set(parts.Acoustic.EnumerateWeights());
        using CancellationTokenSource cancel = new();
        recorder.OnLinear = weight =>
        {
            if (acoustic.Contains(weight)) cancel.Cancel();
        };

        Assert.Throws<OperationCanceledException>(() => parts.Pipeline.Generate(recorder.Backend, Request(), cancel: cancel.Token));

        Assert.Equal("preload,free,preload,free,preload,free,free,free,free", Kinds(recorder));
        Assert.Empty(recorder.Held);

        recorder.OnLinear = null;
        recorder.Clear();
        AssertSameSong(Song(LowVramMode.ForceOff, Request(), out ResidencyRecorder fresh), parts.Pipeline.Generate(recorder.Backend, Request()));
        fresh.Dispose();
    }

    [Fact]
    public void AutoKeepsEverythingResidentWithMuchFreeMemoryAndRunsOneStageAtATimeWithLittle()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.Auto);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();

        recorder.Vram = (1L << 40, 1L << 41);
        Yue2Result roomy = parts.Pipeline.Generate(recorder.Backend, Request());
        // The only call the run makes on the backend is the reading of free memory, once.
        Assert.Empty(recorder.Calls);
        Assert.Equal(1, recorder.VramReads);

        recorder.Clear();
        recorder.Vram = (1_000, 1L << 41);
        Yue2Result tight = parts.Pipeline.Generate(recorder.Backend, Request());
        // What the resident run left is freed first, then the stages run one at a time.
        Assert.Equal("free,free,free,preload,free,preload,free,preload,free,preload,free", Kinds(recorder));
        Assert.Empty(recorder.Held);
        AssertSameSong(roomy, tight);

        // A backend that cannot report its memory is treated as one with none to spare.
        recorder.Clear();
        recorder.Vram = (0, 0);
        parts.Pipeline.Generate(recorder.Backend, Request());
        Assert.Equal(8, recorder.Calls.Count);
    }

    [Fact]
    public void ASecondSongOnACardThatHoldsEverythingStaysResidentOnceThePoolIsHandedBack()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.Auto);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        recorder.Vram = (1L << 40, 1L << 41);
        parts.Pipeline.Generate(recorder.Backend, Request());
        Assert.Empty(recorder.Calls);

        // The first song's caches sit in the pool, so the driver reads little free until the pool is trimmed.
        recorder.Vram = (1_000, 1L << 41);
        recorder.VramAfterTrim = (1L << 40, 1L << 41);
        recorder.Clear();
        parts.Pipeline.Generate(recorder.Backend, Request());

        Assert.Empty(recorder.Calls);
        Assert.Equal("trim", Assert.Single(recorder.Events));
    }

    [Fact]
    public void OneStageAtATimeHandsThePoolBackAfterEveryStageAndOffAndResidentNever()
    {
        using ResidencyRecorder on = ResidencyRecorder.Create(), off = ResidencyRecorder.Create(), auto = ResidencyRecorder.Create();
        using IDisposable onScope = on.Mode(LowVramMode.ForceOn), offScope = off.Mode(LowVramMode.ForceOff), autoScope = auto.Mode(LowVramMode.Auto);
        auto.Vram = (1L << 40, 1L << 41);
        using Yue2Pipeline onPipeline = TinyYue2.Pipeline();
        using Yue2Pipeline offPipeline = TinyYue2.Pipeline();
        using Yue2Pipeline autoPipeline = TinyYue2.Pipeline();

        onPipeline.Generate(on.Backend, Request(Yue2Cot.Full));
        offPipeline.Generate(off.Backend, Request(Yue2Cot.Full));
        autoPipeline.Generate(auto.Backend, Request(Yue2Cot.Full));

        Assert.Equal(["preload", "free", "trim", "preload", "free", "trim", "preload", "free", "trim", "preload", "free", "trim"], on.Events);
        Assert.Empty(off.Events);
        // Auto trims once to read the memory, and a resident run frees nothing, so there is nothing more to hand back.
        Assert.Equal("trim", Assert.Single(auto.Events));
    }

    [Fact]
    public void AutoDisposalFreesWhatAResidentRunLeftOnTheDevice()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.Auto);
        TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        recorder.Vram = (1L << 40, 1L << 41);
        parts.Pipeline.Generate(recorder.Backend, Request());
        Assert.Empty(recorder.Calls);

        parts.Pipeline.Dispose();

        Assert.Equal("free,free,free", Kinds(recorder));
    }

    [Fact]
    public void TheAutoDecisionWeighsTheCachesAndBuffersAndNotOnlyTheWeights()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.Auto);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        Yue2Request request = Request(cfg: 1.5f);
        (long weights, Yue2MemoryEstimate estimate) = parts.Pipeline.EstimateMemory(recorder.Backend, request);
        Assert.True(estimate.ResidentWorking > 0);
        // The pool keeps the language model's caches reserved while the acoustic stage allocates, so a resident run counts both.
        Assert.True(estimate.ResidentWorking >= estimate.ArWorking + estimate.AcousticWorking);
        long needed = weights + weights / 3 + estimate.ResidentWorking;

        // Free memory that covers the weights and their activation margin but not the caches beside them runs sequentially.
        recorder.Vram = (weights + weights / 3, 1L << 41);
        parts.Pipeline.Generate(recorder.Backend, request);
        Assert.NotEmpty(recorder.Calls);

        recorder.Clear();
        recorder.Vram = (needed - 1, 1L << 41);
        parts.Pipeline.Generate(recorder.Backend, request);
        Assert.NotEmpty(recorder.Calls);

        // One byte more and nothing is uploaded or freed: the run stays resident.
        recorder.Clear();
        recorder.Vram = (needed, 1L << 41);
        parts.Pipeline.Generate(recorder.Backend, request);
        Assert.Empty(recorder.Calls);
    }

    [Theory]
    [InlineData(1f)]
    [InlineData(1.5f)]
    public void TheEstimateIsTheSizeOfTheCachesAndBuffersTheRunAllocates(float cfg)
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOff);
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        Yue2Request request = Request(cfg: cfg);
        (_, Yue2MemoryEstimate estimate) = parts.Pipeline.EstimateMemory(recorder.Backend, request);
        List<Tensor> prefixBuffers = [];
        recorder.OnKvAppend = (destination, _, _) =>
        {
            // The acoustic buffers hold every head; the language model's caches hold the grouped ones.
            if (destination.Shape[1] == parts.Config.Nar.NumAttentionHeads && !prefixBuffers.Contains(destination)) prefixBuffers.Add(destination);
        };

        Yue2Result song = parts.Pipeline.Generate(recorder.Backend, request);

        // Four buffers per branch (K and V of two layers), the guided run having two branches; then the prefill's, in the same count.
        int caches = recorder.KvBuffers.Count / 4;
        Assert.Equal(cfg == 1f ? 2 : 3, caches);
        long Bytes(IEnumerable<Tensor> tensors) => tensors.Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType));
        Assert.Equal(estimate.SemanticCaches, Bytes(recorder.KvBuffers.Take(recorder.KvBuffers.Count - 4)));
        Assert.Equal(estimate.PrefillCache, Bytes(recorder.KvBuffers.TakeLast(4)));
        // Five frames, and the two padding frames the acoustic stack adds to each end of a chunk.
        long rope = 2L * (5 + 2) * parts.Config.Nar.HeadDim * sizeof(float);
        Assert.NotEmpty(song.Left);
        Assert.Equal(4, prefixBuffers.Count);
        Assert.Equal(estimate.FlowPrefix, Bytes(prefixBuffers) + rope);
    }

    [Fact]
    public void TheEstimateOfAGuidedRunHoldsTwoSemanticCachesAndAnUnguidedOneHoldsOne()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        Yue2Tokenizer tokenizer = new(TinyYue2.TokenizerJson());
        Yue2Request request = Request();
        int budget = Yue2Protocol.TokensForSeconds(request.MaxDurationSeconds);
        int[] prefix = Yue2Protocol.TokenPrefix(Yue2Cot.Off, tokenizer.Encode(Yue2Protocol.PromptText(Yue2Cot.Off, request.Style, request.Lyrics)), null);
        int[] negative = Yue2Protocol.NegativePrefix(Yue2Cot.Off, tokenizer.Encode(Yue2Protocol.Instruction(Yue2Cot.Off)), null);
        // A cache is layers x kv heads x head dim x 2 (K and V) x 4 bytes (F32) a token, allocated for the prefix plus the whole budget.
        long perToken = 2L * parts.Config.Ar.NumHiddenLayers * parts.Config.Ar.NumKeyValueHeads * parts.Config.Ar.HeadDim * 4;

        Yue2MemoryEstimate plain = parts.Pipeline.EstimateMemory(recorder.Backend, Request(cfg: 1f)).Estimate;
        Yue2MemoryEstimate guided = parts.Pipeline.EstimateMemory(recorder.Backend, Request(cfg: 1.5f)).Estimate;

        Assert.Equal(perToken * (prefix.Length + budget), plain.SemanticCaches);
        Assert.Equal(perToken * (prefix.Length + budget) + perToken * (negative.Length + budget), guided.SemanticCaches);
        Assert.Equal(plain.PrefillCache, guided.PrefillCache);
    }

    [Fact]
    public void TheCacheOfAChunkIsGoneBeforeTheFirstFlowStepAndGoesLayerByLayerWhileThePrefixIsBuilt()
    {
        foreach (LowVramMode mode in new[] { LowVramMode.ForceOff, LowVramMode.ForceOn })
        {
            using ResidencyRecorder recorder = ResidencyRecorder.Create();
            using IDisposable scope = recorder.Mode(mode);
            using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
            HashSet<Tensor> acoustic = Set(parts.Acoustic.EnumerateWeights());
            List<bool> aliveAtFirstFlowStep = [];
            List<bool> layerZeroAliveAtLayerOne = [];
            int prefixAppends = 0;
            recorder.OnKvAppend = (destination, _, _) =>
            {
                if (destination.Shape[1] != parts.Config.Nar.NumAttentionHeads) return;
                // Appends 0 and 1 are layer 0's keys and values, 2 and 3 are layer 1's. The prefill's cache is the last four buffers allocated.
                if (prefixAppends++ == 2)
                {
                    List<Tensor> cache = [.. recorder.KvBuffers.TakeLast(4)];
                    layerZeroAliveAtLayerOne.AddRange(cache.Take(2).Select(IsAlive));
                    layerZeroAliveAtLayerOne.AddRange(cache.Skip(2).Select(IsAlive));
                }
            };
            recorder.OnLinear = weight =>
            {
                if (aliveAtFirstFlowStep.Count == 0 && acoustic.Contains(weight))
                    aliveAtFirstFlowStep.AddRange(recorder.KvBuffers.TakeLast(4).Select(IsAlive));
            };

            parts.Pipeline.Generate(recorder.Backend, Request());

            Assert.Equal(4, aliveAtFirstFlowStep.Count);
            Assert.All(aliveAtFirstFlowStep, alive => Assert.False(alive, $"a cache buffer was still alive at the first flow step ({mode})"));
            // When layer 1 is copied, layer 0's buffers are already gone and layer 1's are still there.
            Assert.Equal([false, false, true, true], layerZeroAliveAtLayerOne);
        }
    }

    [Fact]
    public void AKvCacheGivesBackOneLayerAndKeepsTheOthers()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf parts = TinyYue2.Parts();
        using HartsyInference.LLM.Transformer.IKvCache cache = parts.Ar.CreateCache(8);
        float[] logits = Yue2ArLm.AllocateLogits(Yue2Phase.Semantic);
        parts.Ar.Forward(recorder.Backend, [1, 2, 3], 0, cache, logits, Yue2Phase.Semantic);
        (Tensor Key, Tensor Value)[] export = parts.Ar.ExportPrefix(cache);

        cache.ReleaseLayer(0);

        Assert.False(IsAlive(export[0].Key));
        Assert.False(IsAlive(export[0].Value));
        Assert.True(IsAlive(export[1].Key));
        Assert.Throws<InvalidOperationException>(() => cache.KeyPrefix(0));
        Assert.Equal(3, cache.CurrentLength);
    }

    [Fact]
    public void TheVaeDecodesInSmallerTilesWhenStagesRunOneAtATimeAndTheSamplesAgreeWithinRounding()
    {
        // 1300 codec tokens that cannot end early: two tiles of 1024 frames' core, three of 512.
        Yue2Request request = Request(seconds: 52);
        List<int> offTiles = [], onTiles = [];
        using ResidencyRecorder offRecorder = ResidencyRecorder.Create(), onRecorder = ResidencyRecorder.Create();
        using IDisposable offScope = offRecorder.Mode(LowVramMode.ForceOff), onScope = onRecorder.Mode(LowVramMode.ForceOn);
        using Yue2Pipeline offPipeline = TinyYue2.Pipeline();
        using Yue2Pipeline onPipeline = TinyYue2.Pipeline();

        Yue2Result off = offPipeline.Generate(offRecorder.Backend, request, (stage, _, total) =>
        {
            if (stage == "decode") offTiles.Add(total);
        });
        Yue2Result on = onPipeline.Generate(onRecorder.Backend, request, (stage, _, total) =>
        {
            if (stage == "decode") onTiles.Add(total);
        });

        Assert.Equal(2, offTiles.Distinct().Single());
        Assert.Equal(3, onTiles.Distinct().Single());
        AssertSameWithinRounding(off.Left, on.Left);
        AssertSameWithinRounding(off.Right, on.Right);
    }

    [Fact]
    public void ADecodeAtACoreOf512FramesWritesTheSamplesOneOf1024DoesOnTheTinyDecoder()
    {
        using HartsyInference.Core.Backends.Cpu.CpuBackend cpu = new();
        using OobleckVae vae = new(TinyOobleck.Config);
        vae.LoadWeights(TinyOobleck.Weights(DType.F32));
        using Tensor latent = TinyOobleck.Latent(2600);

        using Tensor whole = vae.Decode(cpu, latent);
        using Tensor wide = vae.DecodeTiled(cpu, latent, OobleckVae.CoreFramesFor(lowMemory: false), OobleckVae.DefaultHaloFrames);
        using Tensor narrow = vae.DecodeTiled(cpu, latent, OobleckVae.CoreFramesFor(lowMemory: true), OobleckVae.DefaultHaloFrames);

        Assert.Equal(1024, OobleckVae.CoreFramesFor(lowMemory: false));
        Assert.Equal(512, OobleckVae.CoreFramesFor(lowMemory: true));
        Assert.Equal(16, OobleckVae.DefaultHaloFrames);
        Assert.Equal(wide.Shape, narrow.Shape);
        AssertSameWithinRounding(wide.AsReadOnlySpan<float>(), narrow.AsReadOnlySpan<float>());
        AssertSameWithinRounding(whole.AsReadOnlySpan<float>(), narrow.AsReadOnlySpan<float>());

        // The tolerance is not loose enough to hide a tile that lacks its halo.
        using Tensor noHalo = vae.DecodeTiled(cpu, latent, OobleckVae.CoreFramesFor(lowMemory: true), 0);
        Assert.ThrowsAny<Exception>(() => AssertSameWithinRounding(whole.AsReadOnlySpan<float>(), noHalo.AsReadOnlySpan<float>()));
    }
}
