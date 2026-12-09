using System.Collections.Concurrent;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>With CFG-parallel and context parallelism no longer declared, the central memory report is what tells the
/// operator H3 runs neither, and the placement still runs rather than being refused.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MiniMaxH3PlacementReportTests : IDisposable
{
    private readonly ConcurrentQueue<string> _warnings = new();

    public MiniMaxH3PlacementReportTests() =>
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Warning) _warnings.Enqueue(message);
        });

    public void Dispose() => Logs.SetLogger((_, message) => Console.Error.WriteLine(message));

    [Fact]
    public void ConfiguredCfgAndContextParallelBackendsAreReportedUnwiredNotRefused()
    {
        string name = "MiniMaxH3Report-" + Guid.NewGuid().ToString("N");
        IVideoRecipe recipe = new MiniMaxH3Recipe();
        using CpuBackend primary = new();
        using CpuBackend cfg = new();
        using CpuBackend rank1 = new();
        RecipeContext context = new()
        {
            CheckpointPath = "h3-placement", Backend = primary, CfgParallelBackend = cfg, CpBackends = [primary, rank1],
        };

        Assert.False(recipe.RefusesUnhonouredPlacements);
        MemorySupportReport.Report(name, context, recipe.MemorySupports, recipe.RefusesUnhonouredPlacements);

        string[] mine = _warnings.Where(m => m.Contains(name, StringComparison.Ordinal)).ToArray();
        Assert.Single(mine, static m => m.Contains("CFG-parallel is configured but not wired", StringComparison.Ordinal));
        Assert.Single(mine, static m => m.Contains("Context parallelism is configured but not wired", StringComparison.Ordinal));
    }
}

/// <summary>MiniMax-H3 declares only what it runs, warns on an unverified build, and sizes its VRAM pre-flight from
/// the sequence it will actually build: stage (a) bounds stage (b) from above, and stage (b) is the layout
/// <see cref="MiniMaxH3Pipeline.Generate"/> builds.</summary>
public sealed class MiniMaxH3TruthfulDeclarationTests
{
    private const int Width = 1344, Height = 768;
    private static readonly int Frames = MiniMaxH3Geometry.AlignFrameCount(124);

    [Fact]
    public void MemorySupportsDoesNotDeclareParallelismH3DoesNotRun()
    {
        MemoryCapabilities declared = new MiniMaxH3Recipe().MemorySupports;
        Assert.False(declared.HasFlag(MemoryCapabilities.CfgParallel));
        Assert.False(declared.HasFlag(MemoryCapabilities.ContextParallel));
        Assert.True(declared.HasFlag(MemoryCapabilities.DitSharding));
        Assert.True(declared.HasFlag(MemoryCapabilities.ComponentPlacement));
    }

    [Fact]
    public async Task UnknownCheckpointPlansWithAnUnverifiedBuildWarning()
    {
        string folder = Path.Combine(Path.GetTempPath(), "h3-unverified-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string file = Path.Combine(folder, "minimax_h3_custom.safetensors");
            SafeTensorsStreamWriter.Write(file, [new SafeTensorsStreamWriter.Entry("x", DType.F32, new TensorShape(4),
                () => (new Tensor(new TensorShape(4), DType.F32), true))]);
            MiniMaxH3Recipe recipe = new MiniMaxH3Recipe();
            ModelSpec spec = new ModelSpec { Requested = "minimax-h3", Modality = Modality.Video, LocalPath = file };
            VideoPlan plan = await VideoProfileResolver.ResolveAsync(spec, new VideoRequest { Prompt = "a fox" },
                VideoRecipeDeclaration.For(recipe, "minimax-h3", null, recipe.Supports), default);

            VideoPlanIssue issue = Assert.Single(plan.Issues, static i => i.Code == "video.profile.unverified");
            Assert.Equal(VideoPlanIssueSeverity.Warning, issue.Severity);
            Assert.Equal("minimax-h3-unrecognized-base", plan.Profile.Id);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public async Task PlanWithoutACheckpointCarriesItsErrorNotTheUnverifiedWarning()
    {
        MiniMaxH3Recipe recipe = new MiniMaxH3Recipe();
        ModelSpec spec = new ModelSpec { Requested = "minimax-h3", Modality = Modality.Video };
        VideoPlan plan = await VideoProfileResolver.ResolveAsync(spec, new VideoRequest { Prompt = "a fox" },
            VideoRecipeDeclaration.For(recipe, "minimax-h3", null, recipe.Supports), default);

        Assert.DoesNotContain(plan.Issues, static i => i.Code == "video.profile.unverified");
        Assert.Contains(plan.Issues, static i => i.Code == "video.model.missing");
    }

    [Fact]
    public void LayoutFactoryEqualsTheConstructorWithGeneratesMapping()
    {
        MiniMaxH3GenerationRequest request = Inner(
            [new MiniMaxH3Keyframe { ResolvedFrameIndex = 0 }],
            [new MiniMaxH3RefBlock { Kind = "image", LatentH = 30, LatentW = 40 },
                new MiniMaxH3RefBlock { Kind = "video_audio", LatentT = 17, LatentH = 45, LatentW = 80, RefAudioT = 93 }]);

        MiniMaxH3PackedLayout factory = MiniMaxH3Pipeline.BuildLayout(321, request);
        MiniMaxH3PackedLayout direct = new MiniMaxH3PackedLayout(321, request.LatentFrames, request.Height / 16,
            request.Width / 16, request.AudioLatentFrames, request.Keyframes, request.Refs, request.FrameCount);

        Assert.Equal(direct.SequenceLength, factory.SequenceLength);
        Assert.Equal(direct.PositionIds, factory.PositionIds);
        Assert.Equal(direct.Segments, factory.Segments);
        // Under CFG the longer branch sets the sequence; a negative text longer than the prompt wins.
        int uncond = new MiniMaxH3PackedLayout(900, request.LatentFrames, request.Height / 16, request.Width / 16,
            request.AudioLatentFrames, request.Keyframes, request.Refs, request.FrameCount).SequenceLength;
        Assert.Equal(uncond, MiniMaxH3Pipeline.PackedSequenceLength(request, 321, 900));
        Assert.Equal(direct.SequenceLength, MiniMaxH3Pipeline.PackedSequenceLength(request, 321, 10));
        Assert.Equal(direct.SequenceLength, MiniMaxH3Pipeline.PackedSequenceLength(request, 321, null));
    }

    [Fact]
    public void WithoutReferencesTheEarlyBoundIsExact()
    {
        VideoRequest request = new VideoRequest { Prompt = "a red fox runs through fresh snow at dawn" };

        MiniMaxH3SequenceBound.EarlyBound early = Early(request, guided: false);
        int exact = MiniMaxH3SequenceBound.Exact(Inner(null, null), Text(request.Prompt, null), null);

        Assert.True(early.Certain);
        Assert.Equal(exact, early.LowerRows);
        Assert.Equal(exact, early.UpperRows);
        Assert.Equal(MiniMaxH3Pipeline.BuildLayout(0, Inner(null, null)).SequenceLength, early.TargetRows);
    }

    [Fact]
    public void GuidedEarlyBoundCoversALongerNegativePrompt()
    {
        VideoRequest request = new VideoRequest
        {
            Prompt = "a fox",
            NegativePrompt = string.Concat(Enumerable.Repeat("blurry, low quality, ", 40)),
        };

        MiniMaxH3SequenceBound.EarlyBound early = Early(request, guided: true);
        int exact = MiniMaxH3SequenceBound.Exact(Inner(null, null), Text(request.Prompt, null),
            Text(request.NegativePrompt, null));

        Assert.Equal(exact, early.LowerRows);
        Assert.Equal(exact, early.UpperRows);
    }

    [Fact]
    public void EarlyBoundCoversOneHdReferenceVideo()
    {
        VideoRequest request = new VideoRequest
        {
            Prompt = "the same fox, now in a forest",
            ReferenceVideos = [new ReferenceVideo { Video = new VideoClip { Data = [0] } }],
        };
        // What EncodeReferences builds for a 300-frame 1920x1080 clip: kept frames snap down onto the target's grid,
        // the Native canvas is the trained 1344x768.
        Clip clip = SimulateClip(1920, 1080, 300, VideoReferenceSizing.Native);
        List<MiniMaxH3TextEncoding.Condition> conditions = [MiniMaxH3TextEncoding.Video(clip.Sampled, clip.Tokens)];

        MiniMaxH3SequenceBound.EarlyBound early = Early(request, guided: false);
        int exact = MiniMaxH3SequenceBound.Exact(Inner(null, [clip.Block(0)]), Text(request.Prompt, conditions), null);

        Assert.Equal((1344, 768), (clip.Width, clip.Height));
        AssertBounds(early, exact);
        Assert.False(early.Certain);
    }

    [Theory]
    [InlineData(VideoReferenceSizing.Native)]
    [InlineData(VideoReferenceSizing.MatchTarget)]
    public void EarlyBoundCoversAMixedReferenceSet(VideoReferenceSizing sizing)
    {
        ImageData Image(int w, int h) => new ImageData { Rgb = new byte[w * h * 3], Width = w, Height = h };
        VideoRequest request = new VideoRequest
        {
            Prompt = "<Picture 1> and <Video 1> share a scene with (a bright moon:1.2)",
            InitImage = Image(1280, 720),
            ReferenceImages = [Image(1024, 1024), Image(640, 480)],
            ReferenceVideos = [new ReferenceVideo
            {
                Video = new VideoClip { Data = [0] },
                Audio = new AudioClip { Data = [0] },
            }],
            ReferenceAudios = [new AudioClip { Data = [0] }],
            ReferenceSizing = sizing,
        };
        int targetAudioT = MiniMaxH3Geometry.AudioLatentFrames(Frames);
        Clip clip = SimulateClip(1280, 720, 60, sizing);
        int soundtrackT = targetAudioT - 10, standaloneT = 80;

        List<MiniMaxH3TextEncoding.Condition> conditions = [MiniMaxH3TextEncoding.Image(Vision(Height, Width))];
        List<MiniMaxH3RefBlock> refs = [];
        foreach (ImageData image in request.ReferenceImages)
        {
            (int tw, int th) = MiniMaxH3RecipePipeline.ReferenceCanvas(image.Width, image.Height, Width, Height, sizing);
            refs.Add(new MiniMaxH3RefBlock { Kind = "image", LatentH = th / 16, LatentW = tw / 16 });
            conditions.Add(MiniMaxH3TextEncoding.Image(Vision(th, tw)));
        }
        refs.Add(clip.Block(soundtrackT));
        conditions.Add(MiniMaxH3TextEncoding.Audio());
        conditions.Add(MiniMaxH3TextEncoding.Video(clip.Sampled, clip.Tokens));
        refs.Add(new MiniMaxH3RefBlock { Kind = "audio", RefAudioT = standaloneT });
        conditions.Add(MiniMaxH3TextEncoding.Audio());

        MiniMaxH3SequenceBound.EarlyBound early = Early(request, guided: false);
        int exact = MiniMaxH3SequenceBound.Exact(
            Inner([new MiniMaxH3Keyframe { ResolvedFrameIndex = 0 }], refs), Text(request.Prompt, conditions), null);

        AssertBounds(early, exact);
        Assert.False(early.Certain);
    }

    [Fact]
    public void EarlyRefusalNeverExceedsTheOldAllowance()
    {
        int target = MiniMaxH3SequenceBound.TargetRows(Width, Height, Frames);
        int legacy = target + MiniMaxH3SequenceBound.LegacyNonTargetAllowance;

        Assert.Equal(legacy, MiniMaxH3SequenceBound.RefusalRows(null, target));
        Assert.Equal(legacy, MiniMaxH3SequenceBound.RefusalRows(new(target, legacy + 4000, legacy + 9000, []), target));
        Assert.Equal(target + 20, MiniMaxH3SequenceBound.RefusalRows(new(target, target + 20, target + 20, []), target));
        // A plain request with a short prompt refuses on no more rows than the old 512-row formula did.
        MiniMaxH3SequenceBound.EarlyBound plain = Early(new VideoRequest { Prompt = "a fox" }, guided: false);
        Assert.True(MiniMaxH3SequenceBound.RefusalRows(plain, target) <= legacy);
    }

    private static void AssertBounds(MiniMaxH3SequenceBound.EarlyBound early, int exact)
    {
        Assert.True(early.LowerRows <= exact, $"lower {early.LowerRows} > exact {exact}");
        Assert.True(early.UpperRows >= exact, $"upper {early.UpperRows} < exact {exact}");
    }

    private static MiniMaxH3SequenceBound.EarlyBound Early(VideoRequest request, bool guided) =>
        MiniMaxH3SequenceBound.Early(request, Width, Height, Frames, guided, Text, Vision);

    /// <summary>A deterministic stand-in tokenizer: one token per character.</summary>
    private static int Text(string prompt, IReadOnlyList<MiniMaxH3TextEncoding.Condition>? conditions) =>
        MiniMaxH3TextEncoding.Build(static s => s.Select(static c => (int)c).ToArray(), prompt, conditions).Length;

    /// <summary>The Qwen3-VL processor's merged-token count on a 32-pixel canvas.</summary>
    private static int Vision(int height, int width) => (height / 32) * (width / 32);

    private static MiniMaxH3GenerationRequest Inner(IReadOnlyList<MiniMaxH3Keyframe>? keyframes,
        IReadOnlyList<MiniMaxH3RefBlock>? refs) => new MiniMaxH3GenerationRequest
    {
        Width = Width,
        Height = Height,
        LatentFrames = MiniMaxH3Geometry.VideoLatentFrames(Frames),
        AudioLatentFrames = MiniMaxH3Geometry.AudioLatentFrames(Frames),
        FrameCount = Frames,
        Keyframes = keyframes,
        Refs = refs,
    };

    private sealed record Clip(int Width, int Height, int LatentT, int Sampled, int Tokens)
    {
        public MiniMaxH3RefBlock Block(int refAudioT) => new MiniMaxH3RefBlock
        {
            Kind = refAudioT > 0 ? "video_audio" : "video",
            LatentT = LatentT,
            LatentH = Height / 16,
            LatentW = Width / 16,
            RefAudioT = refAudioT,
        };
    }

    /// <summary>The block PrepareReferenceVideo and BuildVideoReference produce for a decoded clip.</summary>
    private static Clip SimulateClip(int sourceWidth, int sourceHeight, int decodedFrames, VideoReferenceSizing sizing)
    {
        int kept = MiniMaxH3Geometry.SnapFrameCountDown(Math.Min(decodedFrames, Frames));
        (int w, int h) = MiniMaxH3RecipePipeline.ReferenceCanvas(sourceWidth, sourceHeight, Width, Height, sizing);
        return new Clip(w, h, MiniMaxH3Geometry.VideoLatentFrames(kept),
            MiniMaxH3Geometry.RefVideoSampleIndices(kept).Count, Vision(h, w));
    }
}
