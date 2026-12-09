using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Codec;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>The H3-Image-to-Splat orbit preset with fake video and vision services: the values it takes from the upstream workflow,
/// the canvas, the nominal cameras, the request it sends, the mattes it asks for and the files it writes. No weights.</summary>
public sealed class H3SplatOrbitTests
{
    private static readonly ModelSpec VideoModel = new() { Requested = "minimax-h3-fl2va-base-int8-convrot", Modality = Modality.Video };
    private static readonly ModelSpec Matter = new() { Requested = H3SplatOrbit.MattingModelId, Modality = Modality.Vision };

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
    public async Task RunMattesTheInputOntoGreyThenMattesEveryFrame()
    {
        FakeVision vision = new(coverage: 0.25f);
        FakeVideo video = new(frames: 3, width: 8, height: 4);
        ImageData input = Solid(6, 4, 255);

        int releases = 0;
        H3SplatOrbitResult result = await H3SplatOrbit.RunAsync(video, VideoModel, vision, Matter, new VideoRequest { Prompt = "" }, input,
            releaseBetweenStages: () => releases++);

        Assert.Equal(2, releases);
        // 255 at a quarter coverage over mid-grey (127.5): 255 * 0.25 + 127.5 * 0.75 = 159.375 -> 159.
        Assert.All(result.Still.Rgb, b => Assert.Equal(159, b));
        Assert.Same(result.Still, video.Seen!.InitImage);
        Assert.Same(result.Still, video.Seen.VideoEndFrame);
        Assert.Equal(H3SplatOrbit.Prompt, video.Seen.Prompt);
        Assert.Same(VideoModel, video.SeenModel);
        Assert.Equal(1 + 3, vision.Calls.Count);
        Assert.All(vision.Calls, c => Assert.Equal(VisionMode.Matting, c.Mode));
        Assert.Equal((6, 4), (vision.Calls[0].Image.Width, vision.Calls[0].Image.Height));
        Assert.All(vision.Calls.Skip(1), c => Assert.Equal((8, 4), (c.Image.Width, c.Image.Height)));
        Assert.Equal(3, result.Alphas.Count);
        Assert.All(result.Alphas, a => Assert.All(a, b => Assert.Equal(64, b)));
        Assert.Equal(3, result.Cameras.Count);
        Assert.Equal(180.0, result.Cameras[1].AzimuthDegrees, 9);
    }

    [Fact]
    public async Task WithoutVoidPrepTheInputIsTheStillAndOnlyFramesAreMatted()
    {
        FakeVision vision = new(coverage: 1f);
        FakeVideo video = new(frames: 2, width: 4, height: 4);
        ImageData input = Solid(4, 4, 200);
        int releases = 0;

        H3SplatOrbitResult result = await H3SplatOrbit.RunAsync(video, VideoModel, vision, Matter, new VideoRequest { Prompt = "" }, input,
            voidPrep: false, releaseBetweenStages: () => releases++);

        Assert.Equal(1, releases);
        Assert.Equal(input.Rgb, result.Still.Rgb);
        Assert.Equal(2, vision.Calls.Count);
    }

    [Fact]
    public async Task WriteExtrasWritesTheStillTheRgbaFramesAndTheCameras()
    {
        FakeVision vision = new(coverage: 0.5f);
        FakeVideo video = new(frames: 2, width: 4, height: 2);
        H3SplatOrbitResult result = await H3SplatOrbit.RunAsync(video, VideoModel, vision, Matter, new VideoRequest { Prompt = "" },
            Solid(4, 2, 0));
        string dir = Directory.CreateTempSubdirectory("h3orbit-").FullName;
        try
        {
            IReadOnlyList<string> written = H3SplatOrbit.WriteExtras(result, dir);

            Assert.Equal(1 + 2 + 1, written.Count);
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

    private static ImageData Solid(int width, int height, byte value) =>
        new() { Rgb = Enumerable.Repeat(value, width * height * 3).ToArray(), Width = width, Height = height };

    /// <summary>Returns the same coverage everywhere and records every request.</summary>
    private sealed class FakeVision(float coverage) : IVisionService
    {
        public List<VisionRequest> Calls { get; } = [];

        public Task<VisionResult> RunAsync(ModelSpec spec, VisionRequest request, CancellationToken cancel = default)
        {
            Assert.Same(Matter, spec);
            Calls.Add(request);
            float[] matte = Enumerable.Repeat(coverage, request.Image.Width * request.Image.Height).ToArray();
            return Task.FromResult(new VisionResult { Matte = new VisionArray(matte, request.Image.Height, request.Image.Width) });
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
