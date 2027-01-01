using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Tests;
using HartsyInference.Video.Pipelines;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Parity;

public sealed class Magi2GenerationTests(ITestOutputHelper log)
{
    [Fact]
    public void QueryTilesPreserveFullAttentionAndSinkMass()
    {
        using CpuBackend backend = new();
        const int count = 13;
        using Tensor q = new(new TensorShape(1, 64, count, 128), DType.F32);
        using Tensor k = new(new TensorShape(1, 8, count, 128), DType.F32);
        using Tensor v = new(k.Shape, DType.F32);
        TorchCompatibleNoise.Stream noise = new(42);
        noise.Fill(q.AsSpan<float>());
        noise.Fill(k.AsSpan<float>());
        noise.Fill(v.AsSpan<float>());
        using Tensor rows = new(new TensorShape(count, 64 * 128), DType.F32);
        using Tensor mass = new(new TensorShape(1, 64, count), DType.F32);
        using Tensor tiled = new(rows.Shape, DType.F32);
        using Tensor lse = new(mass.Shape, DType.F32);
        Magi2Block.Attend(backend, rows, mass, q, k, v);
        Magi2Block.Attend(backend, tiled, lse, q, k, v, queryLimit: 6);
        Assert.True(rows.AsReadOnlySpan<float>().SequenceEqual(tiled.AsReadOnlySpan<float>()));
        Assert.True(mass.AsReadOnlySpan<float>().SequenceEqual(lse.AsReadOnlySpan<float>()));
    }

    [Fact]
    public void PacksVideoWithoutTouchingPaddingOrAudio()
    {
        using CpuBackend cpu = new();
        IBackend backend = cpu;
        using Tensor pixels = new(new TensorShape(48, 2), DType.F32);
        using Tensor rows = new(new TensorShape(3, 64), DType.F32);
        using Tensor result = new(pixels.Shape, DType.F32);
        rows.AsSpan<float>().Fill(-1);
        for (int i = 0; i < 96; i++)
            pixels.AsSpan<float>()[i] = i;
        StridedView slots = Magi2Sampler.VideoSlots(2);
        backend.CopyStrided(rows, pixels, StridedCopySpec.Scatter(slots));
        Assert.Equal(95f, rows.AsReadOnlySpan<float>()[64 + 47]);
        Assert.Equal(-1f, rows.AsReadOnlySpan<float>()[48]);
        Assert.Equal(-1f, rows.AsReadOnlySpan<float>()[128]);
        backend.CopyStrided(result, rows, StridedCopySpec.Gather(slots));
        Assert.True(result.AsReadOnlySpan<float>().SequenceEqual(pixels.AsReadOnlySpan<float>()));
    }

    [Fact]
    public async Task RejectsIncompatiblePlacementBeforeLoadingWeights()
    {
        using InferenceEngine engine = new("cpu");
        Magi2Request request = new("", "", "", "", "", "Rain", 32, 32, 0.24, 42);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Video.GenerateMagi2Async(request with { Memory = new() { StorageOffload = "off" } }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Video.GenerateMagi2Async(request with { Memory = new() { ExpertCacheVram = "6MiB" } }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Video.GenerateMagi2Async(request with { Width = 17 }));
    }

    [Theory]
    [InlineData(0.24, 2, 11)]
    [InlineData(10, 63, 431)]
    public void SynchronizesAudioToDecodedFrames(double seconds, int video, int audio) =>
        Assert.Equal((video, audio), Magi2Sampler.Lengths(seconds));

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS")]
    [Trait("Category", "GpuIntegration")]
    public Task GenerateClip() => Generate(32, 32, new() { ExpertCacheRam = "12MiB", ExpertCacheVram = "6MiB" });

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS", "MAGI2_FFMPEG")]
    [Trait("Category", "GpuIntegration")]
    public Task Generate720p() => Generate(1280, 720, null);

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS", "MAGI2_FFMPEG")]
    [Trait("Category", "GpuIntegration")]
    [Trait("Duration", "Long")]
    public Task FullSchedule720p() =>
        Generate(1280, 720, new() { ExpertCacheRam = "3GiB", ExpertCacheVram = "3GiB" }, steps: 16);

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS", "MAGI2_FFMPEG")]
    [Trait("Category", "GpuIntegration")]
    [Trait("Duration", "Long")]
    public Task LongerSchedule720p() => LongerClip(10, 16);

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS", "MAGI2_FFMPEG")]
    [Trait("Category", "GpuIntegration")]
    [Trait("Duration", "Long")]
    public Task LongerSmoke720p() => LongerClip(18, 1);

    private Task LongerClip(int frames, int steps) =>
        Generate(1280, 720, new() { ExpertCacheRam = "1GiB", ExpertCacheVram = "1GiB" }, steps, frames);

    private async Task Generate(int width, int height, MemoryPolicy? memory, int steps = 1, int frames = 6)
    {
        using InferenceEngine engine = new("cuda");
        Magi2Request request = new(PathFor("W4A8"), PathFor("TEXT"), PathFor("WAN"), PathFor("EAR"), PathFor("STATS"),
            "Rain", width, height, frames / 25d, 42, Steps: steps, Memory: memory);
        StepCounter progress = new();
        VideoGenerationResult result = await engine.Video.GenerateMagi2Async(request, progress);
        Assert.Equal(steps, progress.Completed);
        CheckMedia(result, width, height, frames);
        Assert.False(result.Frames[0].Rgb.SequenceEqual(result.Frames[^2].Rgb));
    }

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_FEATURES")]
    [Trait("Category", "GpuIntegration")]
    public void ReusesExpertsBetweenSteps()
    {
        string path = PathFor("W4A8");
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet features = ShardedSafeTensorSet.OpenFiles([PathFor("FEATURES")]);
        using Tensor text = features.ReadTensor("text");
        using CpuBackend host = new();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.CacheWeightCasts = false;
        const long budget = 32 * Magi2Residency.ExpertBytes;
        MoeExpertOffload device = CudaMoeOffload.CreateDeviceOnly(cuda, budget, []);
        using Magi2Residency residency = new(host, budget * 4, device, cuda);
        using Tensor video = new(new TensorShape([1, 48, 1, 1, 1]), DType.F32);
        using Tensor audio = new(new TensorShape(4, 64), DType.F32);
        long firstHits = 0;
        int completed = 0;
        Magi2Sampler.Sample(host, source, text, video, audio, 42, steps: 2, residency, progress: step =>
        {
            completed++;
            Assert.Equal(completed, step);
            log.WriteLine($"Step {step} device {device.Cache.Stats}, host {residency.Stats}, routes {device.Stats}");
            Assert.Equal(budget, device.Cache.Stats.ResidentBytes);
            Assert.Equal(budget * 4, residency.Stats.ResidentBytes);
            Assert.Equal(0, device.Cache.Stats.PinnedExperts);
            Assert.Equal(0, residency.Stats.PinnedExperts);
            Assert.Equal(0, source.MappedShardCount);
            if (step == 1)
            {
                Assert.Equal(0, device.Stats.ResidentRows);
                firstHits = residency.Stats.Hits;
            }
            else
            {
                Assert.True(device.Cache.Stats.Hits > 0 && device.Stats.ResidentRows > 0);
                Assert.True(residency.Stats.Hits > firstHits);
            }
        }, transformerBackend: cuda);
        Assert.Equal(2, completed);
        Assert.True(video.AsReadOnlySpan<float>().ToArray().All(float.IsFinite));
        Assert.True(audio.AsReadOnlySpan<float>().ToArray().All(float.IsFinite));
    }

    [RealWeightsFact("MAGI2_WAN")]
    [Trait("Category", "GpuIntegration")]
    public void WanCudaMatchesHost()
    {
        using CpuBackend host = new();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Tensor video = new(new TensorShape([1, 48, 3, 2, 2]), DType.F32);
        new TorchCompatibleNoise.Stream(42).Fill(video.AsSpan<float>());
        List<VideoFrame> baseline = Magi2Media.DecodeVideo(host, video, PathFor("WAN"), default);
        List<VideoFrame> frames = Magi2Media.DecodeVideo(cuda, video, PathFor("WAN"), default);
        Assert.Equal(10, frames.Count);
        for (int i = 0; i < frames.Count; i++)
        {
            double error = frames[i].Rgb.Zip(baseline[i].Rgb, (x, y) => Math.Abs(x - y)).Average();
            log.WriteLine($"Frame {i} mean absolute RGB difference {error:F3}");
            Assert.InRange(error, 0, 5);
        }
    }

    [RealWeightsFact("MAGI2_WAN")]
    [Trait("Category", "GpuIntegration")]
    public void WanCuda720p()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Tensor video = new(new TensorShape([1, 48, 2, 45, 80]), DType.F32);
        new TorchCompatibleNoise.Stream(42).Fill(video.AsSpan<float>());
        List<VideoFrame> frames = Magi2Media.DecodeVideo(cuda, video, PathFor("WAN"), default);
        Assert.Equal(6, frames.Count);
        Assert.All(frames, frame => Assert.Equal(1280 * 720 * 3, frame.Rgb.Length));
        Assert.False(frames[0].Rgb.SequenceEqual(frames[4].Rgb));
    }

    [RealWeightsFact("MAGI2_TEXT")]
    [Trait("Category", "GpuIntegration")]
    public void EncodeText()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.CacheWeightCasts = false;
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable("MAGI2_TEXT")!, 256);
        using Tensor text = Magi2PromptEncoder.Encode(cuda, model, "Rain");
        log.WriteLine($"Text {text.Shape}");
        Assert.Equal(5120, text.Shape[1]);
        Assert.True(text.Shape[0] >= 3);
        Assert.All(text.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Save("text", text);
    }

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_FEATURES")]
    [Trait("Category", "Integration")]
    public void Sample()
    {
        string path = Environment.GetEnvironmentVariable("MAGI2_W4A8")!;
        using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
            new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
        using ShardedSafeTensorSet features = ShardedSafeTensorSet.OpenFiles([Environment.GetEnvironmentVariable("MAGI2_FEATURES")!]);
        using Tensor text = features.ReadTensor("text");
        using CpuBackend backend = new();
        (int v, int a) = Magi2Sampler.Lengths(0.24);
        using Tensor video = new(new TensorShape([1, 48, v, 2, 2]), DType.F32);
        using Tensor audio = new(new TensorShape(a, 64), DType.F32);
        using Magi2Residency residency = new(backend, 128L << 20);
        Magi2Sampler.Sample(backend, source, text, video, audio, 42, steps: 1, residency);
        Assert.All(video.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Assert.All(audio.AsReadOnlySpan<float>().ToArray(), v => Assert.True(float.IsFinite(v)));
        Save("video", video);
        Save("audio", audio);
    }

    [RealWeightsFact("MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS")]
    [Trait("Category", "Integration")]
    public void DecodeMedia()
    {
        using CpuBackend backend = new();
        using Tensor video = Load("video", new TensorShape([1, 48, 2, 2, 2]));
        using Tensor audio = Load("audio", new TensorShape(11, 64));
        VideoGenerationResult result = Magi2Media.Decode(backend, backend, video, audio, PathFor("WAN"), PathFor("EAR"), PathFor("STATS"), default);
        CheckMedia(result);

        static Tensor Load(string name, TensorShape shape)
        {
            if (Environment.GetEnvironmentVariable("MAGI2_CLIP") is { } dir)
            {
                using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([Path.Combine(dir, name + ".safetensors")]);
                return source.ReadTensor(name);
            }
            Tensor zero = new(shape, DType.F32);
            zero.AsSpan<float>().Clear();
            return zero;
        }
    }

    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS")]
    [Trait("Category", "GpuIntegration")]
    public async Task ResumeClip()
    {
        DirectoryInfo directory = Directory.CreateTempSubdirectory();
        try
        {
            Magi2Request request = new(PathFor("W4A8"), PathFor("TEXT"), PathFor("WAN"), PathFor("EAR"), PathFor("STATS"),
                "Rain", 32, 32, 0.24, 42, Steps: 2);
            using InferenceEngine engine = new("cuda");
            VideoGenerationResult expected = await engine.Video.GenerateMagi2Async(request);
            request = request with { CheckpointDirectory = directory.FullName };
            using CancellationTokenSource stop = new();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                engine.Video.GenerateMagi2Async(request, new StopAfterFirst(stop), stop.Token));
            VideoGenerationResult preview = await engine.Video.GenerateMagi2Async(request with { PreviewCheckpoint = true });
            Assert.Equal(6, preview.Frames.Count);
            StepCounter progress = new(1);
            VideoGenerationResult resumed = await engine.Video.GenerateMagi2Async(request, progress);
            Assert.Equal(2, progress.Completed);
            Assert.Equal(expected.Frames.Count, resumed.Frames.Count);
            for (int i = 0; i < expected.Frames.Count; i++)
                Assert.Equal(expected.Frames[i].Rgb, resumed.Frames[i].Rgb);
            Assert.Equal(expected.Audio!.Channels, resumed.Audio!.Channels);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    /// <summary>Profile the first real step at the dragon clip's token dimensions, without decoding media.</summary>
    [RealWeightsFact("MAGI2_W4A8", "MAGI2_TEXT", "MAGI2_WAN", "MAGI2_EAR", "MAGI2_STATS", "MAGI2_PROMPT_FILE")]
    [Trait("Category", "GpuBenchmark")]
    public async Task ProfileFirstStep()
    {
        using IDisposable profile = KnobProfile.Create("magi2-stages").With(EngineKnobs.StageProfile, true).Push();
        using InferenceEngine engine = new("cuda");
        using CancellationTokenSource stop = new();
        Magi2Request request = new(PathFor("W4A8"), PathFor("TEXT"), PathFor("WAN"), PathFor("EAR"), PathFor("STATS"),
            File.ReadAllText(PathFor("PROMPT_FILE")).Trim(), 640, 352, 4.08, 42, Steps: 6);
        StageProfiler.Reset();
        try
        {
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                engine.Video.GenerateMagi2Async(request, new StopAfterFirst(stop), stop.Token));
            Assert.True(stop.IsCancellationRequested);
            string report = StageProfiler.Report();
            log.WriteLine(report);
            Assert.Contains("magi2.step", report);
            Assert.Contains("magi2.expert.stream", report);
        }
        finally
        {
            StageProfiler.Reset();
        }
    }

    private sealed class StopAfterFirst(CancellationTokenSource stop) : IProgress<int>
    {
        public void Report(int step)
        {
            Assert.Equal(1, step);
            stop.Cancel();
        }
    }

    private sealed class StepCounter(int initial = 0) : IProgress<int>
    {
        public int Completed { get; private set; } = initial;

        public void Report(int step)
        {
            Assert.Equal(Completed + 1, step);
            Completed = step;
            Console.WriteLine($"MAGI-2 completed step {step} at {DateTime.UtcNow:O}");
        }
    }

    private static string PathFor(string key) => Environment.GetEnvironmentVariable("MAGI2_" + key)!;

    private void CheckMedia(VideoGenerationResult result, int width = 32, int height = 32, int frames = 6)
    {
        Assert.Equal(25, result.Fps);
        Assert.Equal(frames, result.Frames.Count);
        Assert.Equal(result.Frames[^2].Rgb, result.Frames[^1].Rgb);
        Assert.All(result.Frames, frame =>
        {
            Assert.Equal(width, frame.Width);
            Assert.Equal(height, frame.Height);
            Assert.Equal(width * height * 3, frame.Rgb.Length);
        });
        Assert.NotNull(result.Audio);
        Assert.Equal(44100, result.Audio.SampleRate);
        Assert.Equal(2, result.Audio.ChannelCount);
        Assert.Equal(frames * (44100 / 25), result.Audio.FrameCount);
        foreach (float[] channel in result.Audio.Channels)
        {
            Assert.True(channel.All(float.IsFinite));
            Assert.Contains(channel, value => value != 0);
        }
        if (Environment.GetEnvironmentVariable("MAGI2_CLIP") is { } output)
        {
            string dir = FrameWriter.WriteFrames(result.Frames.Select(f => f.Rgb).ToArray(), width, height, output, "rain");
            VideoOutputWriter.Written written = VideoOutputWriter.Finish(dir, result.Audio, 25, PathFor("FFMPEG"));
            log.WriteLine(dir);
            Assert.NotNull(written.Mp4Path);
        }
    }

    private static void Save(string name, Tensor value)
    {
        if (Environment.GetEnvironmentVariable("MAGI2_ARTIFACTS") is not { } dir)
            return;
        Directory.CreateDirectory(dir);
        SafeTensorsWriter.Save(Path.Combine(dir, name + ".safetensors"), new Dictionary<string, Tensor> { [name] = value });
    }
}
