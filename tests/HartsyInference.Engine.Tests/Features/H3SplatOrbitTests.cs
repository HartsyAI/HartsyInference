using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Codec;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>The H3-Image-to-Splat orbit preset with fake video and vision services: the values it takes from the upstream workflow,
/// the canvas, the nominal cameras, the request it sends, the mattes it asks for and the files it writes. No weights.</summary>
public sealed class H3SplatOrbitTests
{
    private static readonly ModelSpec VideoModel = new() { Requested = "minimax-h3-fl2va-base-int8-convrot", Modality = Modality.Video };
    private static readonly ModelSpec Matter = new()
    {
        Requested = H3SplatOrbit.MattingModelId,
        Modality = Modality.Vision,
        LocalPath = typeof(H3SplatOrbitTests).Assembly.Location,
    };

    /// <summary>SHA-256 of node 28's prompt in <c>workflows/1_image_to_fullsphere_splat.json</c> at
    /// tazmannner/H3-Image-to-Splat revision 2027c974 (the same text is in the 1-click workflow).</summary>
    [Fact]
    public void PromptIsTheUpstreamRingOnePromptVerbatim()
    {
        string hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(H3SplatOrbit.Prompt)));
        Assert.Equal("bf086d7fc87897fab39d7a7bda5de761b108f610ebd9ea05892e03eded7b4288", hash);
    }

    [Fact]
    public void SettingsAreTheUpstreamWorkflowValues()
    {
        Assert.Equal(124, H3SplatOrbit.Frames);
        Assert.Equal(H3SplatOrbit.Frames, MiniMaxH3Geometry.AlignFrameCount(H3SplatOrbit.Frames));
        Assert.Equal(20, H3SplatOrbit.Steps);
        Assert.Equal(1f, H3SplatOrbit.Cfg);
        Assert.Equal(12f, H3SplatOrbit.FlowShift);
        Assert.Equal(3f, H3SplatOrbit.AudioFlowShift);
        Assert.Equal("birefnet-matting", H3SplatOrbit.MattingModelId);
    }

    [Theory]
    [InlineData(1024, 1536, 832, 1248)] // 2:3, the size the upstream workflow shows for its portrait demo
    [InlineData(2000, 2000, 1024, 1024)]
    [InlineData(1920, 1080, 1376, 768)]
    public void UpstreamCanvasScalesToOneMegapixelOnTheThirtyTwoGrid(int width, int height, int expectedWidth, int expectedHeight)
    {
        Assert.Equal((expectedWidth, expectedHeight), H3SplatOrbit.UpstreamCanvas(width, height));
    }

    [Theory]
    [InlineData(1024, 1536)]
    [InlineData(2000, 2000)]
    [InlineData(1920, 1080)]
    [InlineData(300, 4000)]
    public void CanvasStaysInsideTheH3AreaCap(int width, int height)
    {
        (int w, int h) = H3SplatOrbit.Canvas(width, height);
        Assert.True((long)w * h <= MiniMaxH3Geometry.MaxPixels, $"{w}x{h}");
        Assert.Equal(0, w % MiniMaxH3Geometry.CanvasMultiple);
        Assert.Equal(0, h % MiniMaxH3Geometry.CanvasMultiple);
    }

    [Fact]
    public void PortraitCanvasIsHeldBelowTheUpstreamSize()
    {
        Assert.Equal((800, 1216), H3SplatOrbit.Canvas(1024, 1536));
    }

    [Fact]
    public void CamerasSweepOnceAroundAtEyeLevel()
    {
        IReadOnlyList<H3OrbitView> views = H3SplatOrbit.Cameras(H3SplatOrbit.Frames);
        Assert.Equal(124, views.Count);
        Assert.Equal(0.0, views[0].AzimuthDegrees);
        Assert.Equal(360.0, views[^1].AzimuthDegrees, 9);
        Assert.All(views, v => Assert.Equal(0.0, v.ElevationDegrees));
        for (int i = 1; i < views.Count; i++)
        {
            Assert.Equal(i, views[i].Frame);
            Assert.Equal(360.0 / 123, views[i].AzimuthDegrees - views[i - 1].AzimuthDegrees, 9);
        }
        Assert.Equal(0.0, Assert.Single(H3SplatOrbit.Cameras(1)).AzimuthDegrees);
    }

    [Fact]
    public void ApplyFillsUnsetSettingsAndPinsBothKeyframesToTheStill()
    {
        ImageData still = Solid(1024, 1536, 10);
        VideoRequest applied = H3SplatOrbit.Apply(new VideoRequest { Prompt = "" }, still);
        Assert.Equal(H3SplatOrbit.Prompt, applied.Prompt);
        Assert.Equal(800, applied.Width);
        Assert.Equal(1216, applied.Height);
        Assert.Equal(124, applied.Frames);
        Assert.Equal(20, applied.Steps);
        Assert.Equal(1f, applied.CfgScale);
        Assert.Equal(12f, applied.FlowShift);
        Assert.Equal(3f, applied.AudioFlowShift);
        Assert.Equal(24, applied.Fps);
        Assert.Same(still, applied.InitImage);
        Assert.Same(still, applied.VideoEndFrame);
    }

    [Fact]
    public void ApplyKeepsWhatTheCallerSet()
    {
        VideoRequest applied = H3SplatOrbit.Apply(
            new VideoRequest { Prompt = "my orbit", Steps = 6, Frames = 39, Width = 512, Height = 768, FlowShift = 5f },
            Solid(64, 96, 0));
        Assert.Equal("my orbit", applied.Prompt);
        Assert.Equal(6, applied.Steps);
        Assert.Equal(39, applied.Frames);
        Assert.Equal(512, applied.Width);
        Assert.Equal(768, applied.Height);
        Assert.Equal(5f, applied.FlowShift);
    }

    [Fact]
    public void ApplyRefusesASeparateEndFrame()
    {
        ImageData still = Solid(32, 32, 0);
        Assert.Throws<ArgumentException>(() => H3SplatOrbit.Apply(new VideoRequest { Prompt = "", VideoEndFrame = still }, still));
    }

    [Fact]
    public async Task GenerateMattesTheInputOntoGreyAndSendsTheOrbitRequest()
    {
        FakeVision vision = new(coverage: 0.25f);
        FakeVideo video = new(frames: 3, width: 8, height: 4);
        FakePlanner planner = new(DenseFl2Va());
        ImageData input = Solid(6, 4, 255);
        int releases = 0;

        H3SplatOrbitResult result = await H3SplatOrbit.GenerateAsync(planner, video, VideoModel, vision, Matter,
            new VideoRequest { Prompt = "" }, input, releaseBetweenStages: () => releases++);

        Assert.Equal(2, releases);
        Assert.Same(VideoModel, planner.SeenModel);
        // 255 at a quarter coverage over mid-grey (127.5): 255 * 0.25 + 127.5 * 0.75 = 159.375 -> 159.
        Assert.All(result.Still.Rgb, b => Assert.Equal(159, b));
        Assert.Same(result.Still, video.Seen!.InitImage);
        Assert.Same(result.Still, video.Seen.VideoEndFrame);
        Assert.Equal(H3SplatOrbit.Prompt, video.Seen.Prompt);
        Assert.Same(VideoModel, video.SeenModel);
        VisionRequest only = Assert.Single(vision.Calls);
        Assert.Equal(VisionMode.Matting, only.Mode);
        Assert.Equal((6, 4), (only.Image.Width, only.Image.Height));
        Assert.Equal(3, result.Cameras.Count);
        Assert.Equal(180.0, result.Cameras[1].AzimuthDegrees, 9);
    }

    [Fact]
    public async Task WithoutVoidPrepTheInputIsTheStillAndNothingIsMattedBeforeTheOrbit()
    {
        FakeVision vision = new(coverage: 1f);
        FakeVideo video = new(frames: 2, width: 4, height: 4);
        ImageData input = Solid(4, 4, 200);
        int releases = 0;

        H3SplatOrbitResult result = await H3SplatOrbit.GenerateAsync(new FakePlanner(DenseFl2Va()), video, VideoModel, vision, Matter,
            new VideoRequest { Prompt = "" }, input, voidPrep: false, releaseBetweenStages: () => releases++);

        Assert.Equal(1, releases);
        Assert.Equal(input.Rgb, result.Still.Rgb);
        Assert.Empty(vision.Calls);
    }

    [Theory]
    [InlineData("minimax-h3", VideoTaskFamily.Ref2Va, VideoAccelerationKind.None, VideoAttentionKind.Dense, "FL2VA")]
    [InlineData("minimax-h3", VideoTaskFamily.T2Va, VideoAccelerationKind.None, VideoAttentionKind.Dense, "FL2VA")]
    [InlineData("minimax-h3", VideoTaskFamily.Unknown, VideoAccelerationKind.None, VideoAttentionKind.Dense, "sidecar")]
    [InlineData("minimax-h3", VideoTaskFamily.Fl2Va, VideoAccelerationKind.Turbo, VideoAttentionKind.Dense, "20-step")]
    [InlineData("minimax-h3", VideoTaskFamily.Fl2Va, VideoAccelerationKind.Vsa, VideoAttentionKind.ComfySol64V1, "20-step")]
    [InlineData("wan", VideoTaskFamily.Fl2Va, VideoAccelerationKind.None, VideoAttentionKind.Dense, "wan")]
    public async Task AnythingButTheDenseFl2VaModelIsRefusedBeforeAnythingLoads(string family, VideoTaskFamily task,
        VideoAccelerationKind acceleration, VideoAttentionKind attention, string expected)
    {
        FakeVision vision = new(coverage: 1f);
        FakeVideo video = new(frames: 2, width: 4, height: 4);
        VideoModelProfile profile = Profile(family, task, acceleration, attention);

        NotSupportedException refused = await Assert.ThrowsAsync<NotSupportedException>(() => H3SplatOrbit.GenerateAsync(
            new FakePlanner(profile), video, VideoModel, vision, Matter, new VideoRequest { Prompt = "" }, Solid(4, 4, 0)));

        Assert.Contains(expected, refused.Message);
        Assert.Empty(vision.Calls);
        Assert.Null(video.Seen);
        Assert.Null(H3SplatOrbit.ProfileRefusal(DenseFl2Va()));
    }

    [Fact]
    public async Task AMissingMatterIsRefusedBeforeThePlan()
    {
        FakePlanner planner = new(DenseFl2Va());
        ModelSpec missing = Matter with { LocalPath = Path.Combine(Path.GetTempPath(), "no-such-birefnet.safetensors") };

        await Assert.ThrowsAsync<FileNotFoundException>(() => H3SplatOrbit.GenerateAsync(planner, new FakeVideo(2, 4, 4), VideoModel,
            new FakeVision(1f), missing, new VideoRequest { Prompt = "" }, Solid(4, 4, 0)));
        Assert.Null(planner.SeenModel);
    }

    [Fact]
    public async Task WriteOrbitFilesAndMatteFramesWriteTheStillTheCamerasAndTheRgbaFrames()
    {
        FakeVision vision = new(coverage: 0.5f);
        FakeVideo video = new(frames: 2, width: 4, height: 2);
        H3SplatOrbitResult result = await H3SplatOrbit.GenerateAsync(new FakePlanner(DenseFl2Va()), video, VideoModel, vision, Matter,
            new VideoRequest { Prompt = "" }, Solid(4, 2, 0));
        string dir = Directory.CreateTempSubdirectory("h3orbit-").FullName;
        try
        {
            IReadOnlyList<string> written = H3SplatOrbit.WriteOrbitFiles(result, dir);
            int matted = await H3SplatOrbit.MatteFramesAsync(vision, Matter, result.Generated.Frames, dir);

            Assert.Equal(2, written.Count);
            Assert.Equal(2, matted);
            Assert.True(File.Exists(Path.Combine(dir, "still.png")));
            DecodedPng second = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(Path.Combine(dir, "rgba", "frame_0002.png")));
            Assert.Equal((4, 2), (second.Width, second.Height));
            Assert.Equal(video.Produced[1].Rgb, second.Rgb);
            Assert.NotNull(second.Alpha);
            Assert.All(second.Alpha!, b => Assert.Equal(128, b));

            using JsonDocument cameras = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "cameras.json")));
            JsonElement root = cameras.RootElement;
            Assert.Equal(H3SplatOrbit.PresetId, root.GetProperty("preset").GetString());
            Assert.StartsWith("nominal", root.GetProperty("source").GetString());
            Assert.Equal(4, root.GetProperty("width").GetInt32());
            JsonElement[] frames = [.. root.GetProperty("frames").EnumerateArray()];
            Assert.Equal(2, frames.Length);
            Assert.Equal("rgba/frame_0002.png", frames[1].GetProperty("file").GetString());
            Assert.Equal(360.0, frames[1].GetProperty("azimuth_deg").GetDouble());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task AMatteFailureKeepsTheFramesMattedBeforeIt()
    {
        FakeVision vision = new(coverage: 1f) { FailOnCall = 2 };
        FakeVideo video = new(frames: 3, width: 4, height: 2);
        await video.GenerateAsync(VideoModel, new VideoRequest { Prompt = "" });
        string dir = Directory.CreateTempSubdirectory("h3orbit-").FullName;
        try
        {
            await Assert.ThrowsAsync<InvalidOperationException>(() => H3SplatOrbit.MatteFramesAsync(vision, Matter, video.Produced, dir));

            Assert.True(File.Exists(Path.Combine(dir, "rgba", "frame_0001.png")));
            Assert.False(File.Exists(Path.Combine(dir, "rgba", "frame_0002.png")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static VideoModelProfile DenseFl2Va() =>
        Profile("minimax-h3", VideoTaskFamily.Fl2Va, VideoAccelerationKind.None, VideoAttentionKind.Dense);

    private static VideoModelProfile Profile(string family, VideoTaskFamily task, VideoAccelerationKind acceleration, VideoAttentionKind attention) =>
        new()
        {
            Id = family + "-test",
            DisplayName = family + " test build",
            FamilyId = family,
            Task = task,
            Acceleration = acceleration,
            Attention = attention,
            Defaults = new VideoDefaults { Steps = 20, CfgScale = 1f, Width = 64, Height = 64, Frames = 5, Fps = 24 },
            Features = default,
            ArtifactSha256 = "00",
        };

    private static ImageData Solid(int width, int height, byte value) =>
        new() { Rgb = Enumerable.Repeat(value, width * height * 3).ToArray(), Width = width, Height = height };

    /// <summary>Returns the same coverage everywhere and records every request.</summary>
    private sealed class FakeVision(float coverage) : IVisionService
    {
        public List<VisionRequest> Calls { get; } = [];

        public int FailOnCall { get; init; }

        public Task<VisionResult> RunAsync(ModelSpec spec, VisionRequest request, CancellationToken cancel = default)
        {
            Assert.Same(Matter, spec);
            Calls.Add(request);
            if (Calls.Count == FailOnCall)
                throw new InvalidOperationException("matter failed");
            float[] matte = Enumerable.Repeat(coverage, request.Image.Width * request.Image.Height).ToArray();
            return Task.FromResult(new VisionResult { Matte = new VisionArray(matte, request.Image.Height, request.Image.Width) });
        }
    }

    /// <summary>Plans every request with one fixed profile and records the model it was asked about.</summary>
    private sealed class FakePlanner(VideoModelProfile profile) : IVideoPlanningService
    {
        public ModelSpec? SeenModel { get; private set; }

        public Task<VideoPlan> PlanAsync(ModelSpec spec, VideoRequest request, CancellationToken cancel = default)
        {
            SeenModel = spec;
            return Task.FromResult(new VideoPlan
            {
                Model = spec,
                Profile = profile,
                EffectiveSettings = new VideoEffectiveSettings
                {
                    Width = 64, Height = 64, Frames = 5, Fps = 24, Steps = 20, CfgScale = 1f, Seed = 0,
                    ReferenceSizing = VideoReferenceSizing.Native, LockedFields = default,
                },
                Recipe = RecipeIdentity.For(profile.FamilyId, 1, null),
                Provenance = new Dictionary<string, ResolvedParameter>(),
                Issues = [],
                CacheIdentity = "test",
            });
        }
    }

    /// <summary>Returns frames whose pixels encode their index, and records the request.</summary>
    private sealed class FakeVideo(int frames, int width, int height) : IVideoService
    {
        public VideoRequest? Seen { get; private set; }

        public ModelSpec? SeenModel { get; private set; }

        public List<VideoFrame> Produced { get; } = [];

        public Task<VideoGenerationResult> GenerateAsync(ModelSpec spec, VideoRequest request, IProgress<StepPreview>? progress = null,
            CancellationToken cancel = default)
        {
            Seen = request;
            SeenModel = spec;
            for (int i = 0; i < frames; i++)
            {
                byte[] rgb = Enumerable.Range(0, width * height * 3).Select(p => (byte)((p + (i * 17)) % 251)).ToArray();
                Produced.Add(new VideoFrame { Rgb = rgb, Width = width, Height = height, Index = i });
            }
            return Task.FromResult(VideoGenerationResult.FromFrames(Produced));
        }

        public async IAsyncEnumerable<VideoFrame> GenerateFramesAsync(ModelSpec spec, VideoRequest request,
            IProgress<StepPreview>? progress = null, [EnumeratorCancellation] CancellationToken cancel = default)
        {
            await Task.CompletedTask;
            yield break;
        }
    }
}
