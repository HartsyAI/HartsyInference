using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A YuE2 song continued from the outputs its stages saved: with nothing changed, the same samples as the run that made them, from each stage, under both placements; and a resume
/// loads onto the device only the stages it runs. All on the tiny model.</summary>
public sealed class Yue2ResumeTests
{
    private static Yue2Request Request(Yue2Cot cot = Yue2Cot.Full, float? cfg = null, double seconds = 0.2, int seed = 5, int steps = 2) => new()
    {
        Style = "pop",
        Lyrics = "la",
        Cot = cot,
        CfgScale = cfg,
        Seed = seed,
        MaxDurationSeconds = seconds,
        OdeSteps = steps,
        AbcSampling = Yue2Sampling.Abc with { MaxTokens = 6, MinTokens = 0 },
        SemanticSampling = Yue2Sampling.Semantic with { MinTokens = Yue2Protocol.TokensForSeconds(seconds) },
    };

    private static HashSet<Tensor> Set(IEnumerable<Tensor> tensors) => new(tensors, ReferenceEqualityComparer.Instance);

    private static string Kinds(ResidencyRecorder recorder) => string.Join(",", recorder.Calls.Select(c => c.Kind));

    /// <summary>The two placements a song can run under: one stage at a time, and everything resident.</summary>
    public static TheoryData<LowVramMode, long, Yue2Stage> EveryStageUnderBothPlacements()
    {
        TheoryData<LowVramMode, long, Yue2Stage> data = [];
        foreach (Yue2Stage stage in new[] { Yue2Stage.Semantic, Yue2Stage.Acoustic, Yue2Stage.Decode })
        {
            data.Add(LowVramMode.ForceOn, 0, stage);
            data.Add(LowVramMode.Auto, 1L << 40, stage);
        }
        return data;
    }

    private static Yue2Result Run(Yue2Pipeline pipeline, ResidencyRecorder recorder, LowVramMode mode, long free, Yue2Request request, Yue2Resume? resume = null,
        OobleckVae? decoder = null)
    {
        recorder.Vram = (free, free);
        using IDisposable scope = recorder.Mode(mode);
        return pipeline.Generate(recorder.Backend, request, resume: resume, decoder: decoder);
    }

    [Theory]
    [MemberData(nameof(EveryStageUnderBothPlacements))]
    public void AResumeWithNothingChangedGivesTheSamplesOfTheRunThatSavedIt(LowVramMode mode, long free, Yue2Stage from)
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline direct = TinyYue2.Pipeline();
        Yue2Result expected = Run(direct, recorder, mode, free, Request());
        Assert.NotEmpty(expected.Left);
        Assert.NotNull(expected.Stages);

        using Yue2Pipeline resumed = TinyYue2.Pipeline();
        Yue2Result actual = Run(resumed, recorder, mode, free, Request(), new Yue2Resume(from, expected.Stages));

        Assert.Equal(expected.Left, actual.Left);
        Assert.Equal(expected.Right, actual.Right);
        Assert.Equal(expected.Abc, actual.Abc);
        Assert.Equal(expected.Stages.Codec, actual.Stages!.Codec);
        Assert.Equal(expected.Stages.Latents, actual.Stages.Latents);
        Assert.Equal(expected.Stages.ScoreIds, actual.Stages.ScoreIds);
    }

    [Fact]
    public void AResumeAtTheSemanticStageUsesTheSavedScoreIdsNotAnEncodingOfItsText()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline direct = TinyYue2.Pipeline();
        Yue2Result first = Run(direct, recorder, LowVramMode.ForceOff, 0, Request());
        Assert.NotEmpty(first.Stages!.ScoreIds);
        // The ids the model wrote are not what the tokenizer makes of their text: hand the resume other ids under the same text.
        Yue2Stages edited = first.Stages with { ScoreIds = [.. first.Stages.ScoreIds.Reverse()] };

        using Yue2Pipeline resumed = TinyYue2.Pipeline();
        Yue2Result viaIds = Run(resumed, recorder, LowVramMode.ForceOff, 0, Request(), new Yue2Resume(Yue2Stage.Semantic, edited));
        Yue2Result viaSaved = Run(resumed, recorder, LowVramMode.ForceOff, 0, Request(), new Yue2Resume(Yue2Stage.Semantic, first.Stages));

        Assert.Equal(first.Left, viaSaved.Left);
        Assert.Equal(edited.ScoreIds, viaIds.Stages!.ScoreIds);
    }

    [Fact]
    public void AnotherScoreTextAtTheSemanticStageIsEncodedAndItsIdsAreSaved()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline direct = TinyYue2.Pipeline();
        Yue2Result first = Run(direct, recorder, LowVramMode.ForceOff, 0, Request());
        Yue2Request another = Request() with { Abc = "X:1\nK:C\nCDEF|\n" };

        using Yue2Pipeline resumed = TinyYue2.Pipeline();
        Yue2Result actual = Run(resumed, recorder, LowVramMode.ForceOff, 0, another, new Yue2Resume(Yue2Stage.Semantic, first.Stages!));

        Assert.Equal("X:1\nK:C\nCDEF|\n", actual.Stages!.ScoreText);
        Assert.Equal("X:1\nK:C\nCDEF|\n".Length, actual.Stages.ScoreIds.Length);
        Assert.NotEqual(first.Stages!.ScoreIds, actual.Stages.ScoreIds);
    }

    [Fact]
    public void AResumeAtTheAcousticStageWithAnotherSeedOrMoreStepsKeepsTheTokensAndChangesTheLatents()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline direct = TinyYue2.Pipeline();
        Yue2Result first = Run(direct, recorder, LowVramMode.ForceOff, 0, Request());
        Yue2Resume resume = new(Yue2Stage.Acoustic, first.Stages!);

        using Yue2Pipeline resumed = TinyYue2.Pipeline();
        Yue2Result seeded = Run(resumed, recorder, LowVramMode.ForceOff, 0, Request(seed: 99), resume);
        Yue2Result stepped = Run(resumed, recorder, LowVramMode.ForceOff, 0, Request(steps: 3), resume);

        Assert.Equal(first.Stages!.Codec, seeded.Stages!.Codec);
        Assert.Equal(first.Stages.Codec, stepped.Stages!.Codec);
        Assert.NotEqual(first.Stages.Latents, seeded.Stages.Latents);
        Assert.NotEqual(first.Stages.Latents, stepped.Stages.Latents);
        Assert.NotEqual(first.Left, seeded.Left);
    }

    [Fact]
    public void AResumeAtTheDecodeStageUploadsOnlyTheVae()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf direct = TinyYue2.Parts();
        Yue2Result first = Run(direct.Pipeline, recorder, LowVramMode.ForceOff, 0, Request());

        using TinyYue2.YuePartsOf resumed = TinyYue2.Parts();
        Yue2Result actual = Run(resumed.Pipeline, recorder, LowVramMode.ForceOn, 0, Request(), new Yue2Resume(Yue2Stage.Decode, first.Stages!));

        Assert.Equal(first.Left, actual.Left);
        Assert.Equal("preload,free", Kinds(recorder));
        Assert.True(Set(resumed.Vae.EnumerateDecoderWeights()).SetEquals(recorder.Calls[0].Tensors));
        Assert.Empty(recorder.Held);
    }

    [Fact]
    public void AResumeAtTheAcousticStageUploadsTheLanguageModelWithoutItsFullHeadThenTheAcousticStackThenTheVae()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf direct = TinyYue2.Parts();
        Yue2Result first = Run(direct.Pipeline, recorder, LowVramMode.ForceOff, 0, Request());

        using TinyYue2.YuePartsOf resumed = TinyYue2.Parts();
        Run(resumed.Pipeline, recorder, LowVramMode.ForceOn, 0, Request(), new Yue2Resume(Yue2Stage.Acoustic, first.Stages!));

        Assert.Equal("preload,free,preload,free,preload,free", Kinds(recorder));
        Assert.True(Set(resumed.Ar.EnumerateWeights(includeFullHead: false, includeRedundantSplits: false)).SetEquals(recorder.Calls[0].Tensors));
        Assert.True(Set(resumed.Acoustic.EnumerateWeights()).SetEquals(recorder.Calls[2].Tensors));
        Assert.True(Set(resumed.Vae.EnumerateDecoderWeights()).SetEquals(recorder.Calls[4].Tensors));
    }

    [Fact]
    public void TheMemoryEstimateCountsOnlyTheStagesThatRun()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline pipeline = TinyYue2.Pipeline();
        Yue2Result first = Run(pipeline, recorder, LowVramMode.ForceOff, 0, Request());
        Yue2Request request = Request();

        (long whole, Yue2MemoryEstimate wholeEstimate) = pipeline.EstimateMemory(recorder.Backend, request);
        (long semantic, Yue2MemoryEstimate semanticEstimate) = pipeline.EstimateMemory(recorder.Backend, request, new Yue2Resume(Yue2Stage.Semantic, first.Stages!));
        (long acoustic, Yue2MemoryEstimate acousticEstimate) = pipeline.EstimateMemory(recorder.Backend, request, new Yue2Resume(Yue2Stage.Acoustic, first.Stages!));
        (long decode, Yue2MemoryEstimate decodeEstimate) = pipeline.EstimateMemory(recorder.Backend, request, new Yue2Resume(Yue2Stage.Decode, first.Stages!));

        Assert.True(whole >= semantic && semantic >= acoustic && acoustic > decode, $"{whole} {semantic} {acoustic} {decode}");
        Assert.True(wholeEstimate.ScoreCache > 0);
        Assert.Equal(0, semanticEstimate.ScoreCache);
        Assert.True(semanticEstimate.SemanticCaches > 0);
        Assert.Equal(0, acousticEstimate.SemanticCaches);
        Assert.Equal(0, decodeEstimate.SemanticCaches);
        Assert.Equal(0, decodeEstimate.ScoreCache);
        Assert.True(decodeEstimate.ResidentWorking < acousticEstimate.ResidentWorking);
        Assert.True(decode * 10 < acoustic, $"a decode resume weighs the VAE only: {decode} against {acoustic}");
    }

    [Fact]
    public void ASavedStageThePipelineCannotContinueFromIsRefusedBeforeAnyWork()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using Yue2Pipeline pipeline = TinyYue2.Pipeline();
        Yue2Result first = Run(pipeline, recorder, LowVramMode.ForceOff, 0, Request());
        Yue2Stages good = first.Stages!;
        float[] nan = [.. good.Latents!];
        nan[3] = float.NaN;
        (string What, Yue2Resume Resume)[] bad =
        [
            ("start at the score", new Yue2Resume(Yue2Stage.Score, good)),
            ("no codec at the acoustic stage", new Yue2Resume(Yue2Stage.Acoustic, good with { Codec = null })),
            ("an empty codec", new Yue2Resume(Yue2Stage.Acoustic, good with { Codec = [] })),
            ("a codec id past the codec", new Yue2Resume(Yue2Stage.Acoustic, good with { Codec = [.. good.Codec!.Select(_ => Yue2Protocol.CodecSize)] })),
            ("a negative codec id", new Yue2Resume(Yue2Stage.Acoustic, good with { Codec = [-1] })),
            ("no latents at the decode stage", new Yue2Resume(Yue2Stage.Decode, good with { Latents = null })),
            ("latents that are no whole frames", new Yue2Resume(Yue2Stage.Decode, good with { Latents = good.Latents![..^1] })),
            ("a latent that is not finite", new Yue2Resume(Yue2Stage.Decode, good with { Latents = nan })),
            ("a score id past the vocabulary", new Yue2Resume(Yue2Stage.Semantic, good with { ScoreIds = [Yue2Protocol.VocabSize] })),
        ];

        foreach ((string what, Yue2Resume resume) in bad)
        {
            recorder.Clear();
            Assert.True(Record.Exception(() => Run(pipeline, recorder, LowVramMode.ForceOn, 0, Request(), resume)) is ArgumentException, what);
            Assert.Empty(recorder.Calls);
        }
    }

    [Fact]
    public void AnAlternateDecoderChangesOnlyTheSamplesAndLoadsNeitherOtherStage()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf direct = TinyYue2.Parts();
        Yue2Result first = Run(direct.Pipeline, recorder, LowVramMode.ForceOff, 0, Request());
        using OobleckVae other = new(TinyOobleck.ConfigWith(4, direct.Config.LatentDim));
        other.LoadWeights(TinyOobleck.Weights(DType.F32, inputChannels: direct.Config.LatentDim, seed: 21));

        using TinyYue2.YuePartsOf resumed = TinyYue2.Parts();
        Yue2Result swapped = Run(resumed.Pipeline, recorder, LowVramMode.ForceOn, 0, Request(), new Yue2Resume(Yue2Stage.Decode, first.Stages!), other);

        Assert.Equal(first.Left.Length, swapped.Left.Length);
        Assert.NotEqual(first.Left, swapped.Left);
        Assert.Equal("preload,free", Kinds(recorder));
        Assert.True(Set(other.EnumerateDecoderWeights()).SetEquals(recorder.Calls[0].Tensors));

        // Back to the checkpoint's own decoder: the standard samples again, and the alternate's weights are no longer held.
        recorder.Clear();
        Yue2Result standard = Run(resumed.Pipeline, recorder, LowVramMode.ForceOn, 0, Request(), new Yue2Resume(Yue2Stage.Decode, first.Stages!));
        Assert.Equal(first.Left, standard.Left);
        Assert.True(Set(resumed.Vae.EnumerateDecoderWeights()).SetEquals(recorder.Calls[0].Tensors));
        resumed.Pipeline.DropAlternate(recorder.Backend, other);
        Assert.Empty(recorder.Held);
    }

    [Fact]
    public void AResidentRunFreesTheAlternateDecoderWithTheOtherStagesWhenThePipelineEnds()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        Yue2Stages stages;
        int latentDim;
        using (TinyYue2.YuePartsOf direct = TinyYue2.Parts())
        {
            stages = Run(direct.Pipeline, recorder, LowVramMode.Auto, 1L << 40, Request()).Stages!;
            latentDim = direct.Config.LatentDim;
        }
        using OobleckVae other = new(TinyOobleck.ConfigWith(4, latentDim));
        other.LoadWeights(TinyOobleck.Weights(DType.F32, inputChannels: latentDim, seed: 21));
        TinyYue2.YuePartsOf resumed = TinyYue2.Parts();
        try
        {
            Run(resumed.Pipeline, recorder, LowVramMode.Auto, 1L << 40, Request(), new Yue2Resume(Yue2Stage.Decode, stages), other);
            recorder.Clear();
        }
        finally
        {
            resumed.Pipeline.Dispose();
        }

        // What a resident run left on the card is freed when the pipeline ends, the alternate decoder's weights among them.
        Assert.Contains(recorder.Calls, call => Set(other.EnumerateDecoderWeights()).IsSubsetOf(call.Tensors));
        resumed.Dispose();
    }

    [Fact]
    public void ARunThatFailsFreesTheAlternateDecoderToo()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf direct = TinyYue2.Parts();
        Yue2Result first = Run(direct.Pipeline, recorder, LowVramMode.ForceOff, 0, Request());
        using OobleckVae other = new(TinyOobleck.ConfigWith(4, direct.Config.LatentDim));
        other.LoadWeights(TinyOobleck.Weights(DType.F32, inputChannels: direct.Config.LatentDim, seed: 21));
        using TinyYue2.YuePartsOf resumed = TinyYue2.Parts();
        using CancellationTokenSource cancel = new();
        // Long enough for two decode tiles, and cancelled after the first: the alternate decoder is on the card when the run fails.
        Yue2Stages longer = first.Stages! with { Latents = new float[700 * direct.Config.LatentDim] };

        recorder.Vram = (0, 0);
        using IDisposable scope = recorder.Mode(LowVramMode.ForceOn);
        Assert.ThrowsAny<OperationCanceledException>(() => resumed.Pipeline.Generate(recorder.Backend, Request(), (stage, _, _) => { if (stage == "decode") cancel.Cancel(); },
            cancel.Token, new Yue2Resume(Yue2Stage.Decode, longer), other));

        Assert.Empty(recorder.Held);
    }

    /// <summary>A small acoustic context makes the song several chunks, so the chunks are joined from the saved latents exactly as the direct run joined them.</summary>
    [Fact]
    public void ASongOfSeveralAcousticChunksResumesToTheSameSamplesFromTheAcousticAndTheDecodeStages()
    {
        // A context of 600 tokens leaves a chunk of about 280 frames; 700 frames make three. The tiny stack needs positions for a whole chunk.
        Yue2Config config = TinyYue2.Config with { MaxLatentFrames = 300 };
        Yue2Request request = Request(Yue2Cot.Off, 1f, seconds: 700 / 25.0) with
        {
            AcousticContext = 600,
            SemanticSampling = Yue2Sampling.Semantic with { MinTokens = 700 },
        };
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        using TinyYue2.YuePartsOf direct = TinyYue2.Parts(custom: config);
        Yue2Result expected = Run(direct.Pipeline, recorder, LowVramMode.ForceOn, 0, request);
        int frames = expected.Stages!.Codec!.Length;
        Assert.Equal(700, frames);
        Assert.True(frames > 2 * Yue2Protocol.ChunkSize(0, 600) - 10, "the song must take three chunks");

        using TinyYue2.YuePartsOf fromAcoustic = TinyYue2.Parts(custom: config);
        Yue2Result a = Run(fromAcoustic.Pipeline, recorder, LowVramMode.ForceOn, 0, request, new Yue2Resume(Yue2Stage.Acoustic, expected.Stages));
        using TinyYue2.YuePartsOf fromDecode = TinyYue2.Parts(custom: config);
        Yue2Result d = Run(fromDecode.Pipeline, recorder, LowVramMode.ForceOn, 0, request, new Yue2Resume(Yue2Stage.Decode, expected.Stages));

        Assert.Equal(expected.Left, a.Left);
        Assert.Equal(expected.Left, d.Left);
        Assert.Equal(expected.Stages.Latents, a.Stages!.Latents);

        // The resident placement decodes in the larger tile. On the tiny model the two agree within 1e-5 (asserted below). On the 3060 with real weights they are NOT identical: max 8.2e-4, SNR 73 dB (measured; docs/Checklists/MODEL_STATUS_AUDIO.md). This tiny check is not evidence of bit equality on real weights.
        using TinyYue2.YuePartsOf resident = TinyYue2.Parts(custom: config);
        Yue2Result wide = Run(resident.Pipeline, recorder, LowVramMode.ForceOff, 0, request);
        Assert.Equal(expected.Left.Length, wide.Left.Length);
        Assert.True(expected.Left.Zip(wide.Left).All(pair => Math.Abs(pair.First - pair.Second) < 1e-5f), "on the tiny model the two tile sizes agree within 1e-5");
    }
}
