using System.Runtime.CompilerServices;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Codec;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>Skips unless <c>H3_ORBIT_REAL_INPUT</c> (a subject photo, PNG), <c>H3_ORBIT_REAL_BIREFNET</c> (the BiRefNet-matting
/// <c>model.safetensors</c>) and <c>H3_ORBIT_REAL_OUT</c> (an output folder) are all set.</summary>
public sealed class H3OrbitRealMatteFactAttribute : FactAttribute
{
    public H3OrbitRealMatteFactAttribute()
    {
        if (H3SplatOrbitRealMatteTests.Input is null || H3SplatOrbitRealMatteTests.Weights is null || H3SplatOrbitRealMatteTests.Output is null)
        {
            Skip = "SKIPPED: H3_ORBIT_REAL_INPUT, H3_ORBIT_REAL_BIREFNET and H3_ORBIT_REAL_OUT are not all set; "
                + "the real BiRefNet run did not execute.";
        }
    }
}

/// <summary>The orbit preset's two matting steps on the real BiRefNet-matting weights: the grey-void still from a subject photo,
/// and a matte per frame. The H3 generation is NOT run: a stand-in returns the still and its mirror image as the frames, so this
/// shows the matting and the files, not an orbit.</summary>
public sealed class H3SplatOrbitRealMatteTests(ITestOutputHelper output)
{
    internal static string? Input => Environment.GetEnvironmentVariable("H3_ORBIT_REAL_INPUT");

    internal static string? Weights => Environment.GetEnvironmentVariable("H3_ORBIT_REAL_BIREFNET");

    internal static string? Output => Environment.GetEnvironmentVariable("H3_ORBIT_REAL_OUT");

    [H3OrbitRealMatteFact]
    [Trait("Category", "GpuIntegration")]
    public async Task VoidStillAndFrameMattesOnRealBiRefNet()
    {
        string backend = Environment.GetEnvironmentVariable("H3_ORBIT_REAL_BACKEND") ?? "cuda";
        using InferenceEngine engine = new InferenceEngine(backend);
        ModelSpec matter = new()
        {
            Requested = H3SplatOrbit.MattingModelId,
            Modality = Modality.Vision,
            Catalog = ModelCatalog.Find(H3SplatOrbit.MattingModelId),
            LocalPath = Weights,
        };
        (byte[] rgb, int width, int height) = PngDecoder.DecodeFromFile(Input!);
        ImageData input = new() { Rgb = rgb, Width = width, Height = height };
        MirrorVideo video = new();
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();

        string dir = Output!;
        Directory.CreateDirectory(dir);
        ImageData still = await H3SplatOrbit.VoidStillAsync(engine.Vision, matter, input);
        VideoGenerationResult generated = await video.GenerateAsync(new ModelSpec { Requested = "stand-in", Modality = Modality.Video },
            H3SplatOrbit.Apply(new VideoRequest { Prompt = "" }, still));
        H3SplatOrbitResult result = new(still, generated, H3SplatOrbit.Cameras(generated.Frames.Count));
        IReadOnlyList<string> written = H3SplatOrbit.WriteOrbitFiles(result, dir);
        int matted = await H3SplatOrbit.MatteFramesAsync(engine.Vision, matter, generated.Frames, dir);
        output.WriteLine($"{backend}: {width}x{height}, {matted} frame mattes + still in {clock.Elapsed.TotalSeconds:0.0} s; "
            + $"wrote {written.Count + matted} files to {dir}");
        foreach (VideoFrame frame in generated.Frames)
        {
            DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(Path.Combine(dir, "rgba", $"frame_{frame.Index + 1:D4}.png")));
            double mean = png.Alpha!.Average(b => (double)b) / 255.0;
            output.WriteLine($"matte coverage {mean:0.000}");
            Assert.InRange(mean, 0.02, 0.98);
        }
        // The canvas the orbit would have asked for.
        output.WriteLine($"orbit canvas {video.Seen!.Width}x{video.Seen.Height}, {video.Seen.Frames} frames, {video.Seen.Steps} steps");
    }

    /// <summary>Stands in for H3: returns the still, its mirror image and the still again.</summary>
    private sealed class MirrorVideo : IVideoService
    {
        public VideoRequest? Seen { get; private set; }

        public Task<VideoGenerationResult> GenerateAsync(ModelSpec spec, VideoRequest request, IProgress<StepPreview>? progress = null,
            CancellationToken cancel = default)
        {
            Seen = request;
            ImageData still = request.InitImage!;
            byte[] mirrored = new byte[still.Rgb.Length];
            for (int y = 0; y < still.Height; y++)
            {
                for (int x = 0; x < still.Width; x++)
                {
                    Array.Copy(still.Rgb, ((y * still.Width) + x) * 3, mirrored, ((y * still.Width) + (still.Width - 1 - x)) * 3, 3);
                }
            }
            VideoFrame[] frames =
            [
                new() { Rgb = still.Rgb, Width = still.Width, Height = still.Height, Index = 0 },
                new() { Rgb = mirrored, Width = still.Width, Height = still.Height, Index = 1 },
                new() { Rgb = still.Rgb, Width = still.Width, Height = still.Height, Index = 2 },
            ];
            return Task.FromResult(VideoGenerationResult.FromFrames(frames));
        }

        public async IAsyncEnumerable<VideoFrame> GenerateFramesAsync(ModelSpec spec, VideoRequest request,
            IProgress<StepPreview>? progress = null, [EnumeratorCancellation] CancellationToken cancel = default)
        {
            await Task.CompletedTask;
            yield break;
        }
    }
}
