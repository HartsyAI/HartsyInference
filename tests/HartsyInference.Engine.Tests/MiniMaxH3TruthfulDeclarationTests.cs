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

/// <summary>MiniMax-H3 declares only what it runs, warns on an unverified build, and builds its packed layout through
/// one factory that the VRAM pre-flight shares.</summary>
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

    /// <summary>The unsloth FL2VA Q2_K build loads and decodes as gguf-py does but renders a lattice, so its exact bytes plan as a
    /// rejected build with an error naming why, not as an unverified base build.</summary>
    [Fact]
    public async Task TheQ2KBuildPlansAsAnUnusableBuildError()
    {
        const string q2kSha256 = "696866a3c98ea0bb7e96b8a273aafb7c588ca8e6fb669303956eb270cedb68aa";
        string folder = Path.Combine(Path.GetTempPath(), "h3-q2k-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        string file = Path.Combine(folder, "minimax_h3_fl2va_pruned-Q2_K.safetensors");
        try
        {
            SafeTensorsStreamWriter.Write(file, [new SafeTensorsStreamWriter.Entry("x", DType.F32, new TensorShape(4),
                () => (new Tensor(new TensorShape(4), DType.F32), true))]);
            // The real file is 6.7 GB; seed the hash cache with its published sha256 for this stand-in's exact file state.
            await VideoCheckpointHashCache.RecordVerifiedSha256Async(file, q2kSha256);
            MiniMaxH3Recipe recipe = new MiniMaxH3Recipe();
            ModelSpec spec = new ModelSpec { Requested = "minimax-h3", Modality = Modality.Video, LocalPath = file };
            VideoPlan plan = await VideoProfileResolver.ResolveAsync(spec, new VideoRequest { Prompt = "a fox" },
                VideoRecipeDeclaration.For(recipe, "minimax-h3", null, recipe.Supports), default);

            VideoPlanIssue issue = Assert.Single(plan.Issues, static i => i.Code == VideoRejectionCodes.UnusableBuild);
            Assert.Equal(VideoPlanIssueSeverity.Error, issue.Severity);
            Assert.Contains("Q4_K", issue.Message, StringComparison.Ordinal);
            Assert.DoesNotContain(plan.Issues, static i => i.Code == VideoRejectionCodes.IncompatibleLayout);
            Assert.True(VideoProfileManifest.TryGetById("minimax-h3-fl2va-base-q2-k-gguf", out VideoKnownArtifact? known));
            Assert.Equal(VideoProfileArtifactRole.Rejected, known!.Role);
        }
        finally
        {
            VideoCheckpointHashCache.RemovePersistent(file);
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>The layout rejections keep their original code.</summary>
    [Fact]
    public void InputMajorConvRotStaysAnIncompatibleLayout()
    {
        Assert.True(VideoProfileManifest.TryGetByHash("1dfe28c517a937fb9876f0975f224fd6e7ecb8744219f89bb8ba954403e10dc3",
            out VideoKnownArtifact? known));
        Assert.Equal(VideoRejectionCodes.IncompatibleLayout, known!.RejectionCode);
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
}
