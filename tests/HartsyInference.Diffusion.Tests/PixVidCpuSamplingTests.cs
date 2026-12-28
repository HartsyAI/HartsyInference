using System.Diagnostics;
using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Video;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>One CPU sampling step with the released PixVid 1.3B transformer and pixel head.
/// Synthetic text features isolate the sampler from umT5. This checks numerical integrity and RGB layout,
/// without testing prompt encoding, quality, full-size memory requirements or upstream parity.</summary>
[Trait("Category", "Integration")]
[Collection(DeviceMemoryCollection.Name)]
public sealed class PixVidCpuSamplingTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_PIXVID_1P3B";
    private const int Width = 128, Height = 96, Frames = 2;

    [RealWeightsFact(Weights)]
    public void RealTransformerAndPixelHeadProduceTwoFiniteDistinctFrames()
    {
        string path = Environment.GetEnvironmentVariable(Weights)!;
        PixVidRelease release = PixVidRelease.ReadBeside(path);
        Assert.Equal(new PixVidRelease("t2v-1p3b-480p", 15, 0.05f, 832, 480, 21), release);
        IReadOnlyList<string> shards = HfCheckpointDirectory.CheckpointFiles(path);
        Assert.Single(shards);

        using Process process = Process.GetCurrentProcess();
        Stopwatch elapsed = Stopwatch.StartNew();
        long baseline = NativeBuffer.LiveBytes;
        Sample("before load");
        try
        {
            using CpuBackend backend = new();
            using CheckpointSource source = CheckpointSource.OpenShards(shards);
            Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(source.Weights, source.Header.Metadata).Transformer;
            WanVideoConfig config = WanConfigDetector.Detect(weights);
            Assert.True(config.PredictsPixels);
            Assert.Equal(1536, config.InnerDim);
            Assert.Equal((1, 16, 16), config.PatchSize);
            Assert.Equal(PixVidRecipe.TextDim, config.TextDim);
            using ConvPixelHead head = new(config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(weights));
            using WanVideoTransformer transformer = new(config) { OutputHead = head };
            transformer.LoadWeights(weights);
            PixelVideoConfig sampling = PixVidRecipe.ConfigFor(release, weights);
            using PixelVideoPipeline pipeline = new(backend, transformer, config, sampling);
            using Tensor text = new(new TensorShape(WanVideoRecipe.TokenLength, PixVidRecipe.TextDim), DType.F32);
            text.AsSpan<float>().Clear();
            VideoGenerationRequest request = new()
            {
                Prompt = "", Width = Width, Height = Height, NumFrames = Frames, Steps = 1, CfgScale = 1f, Seed = 42,
            };
            Sample("loaded");

            // Inspect the sample before RGB clipping and rounding can hide invalid floating-point values.
            using Tensor clip = pipeline.Denoise(text, null, request, null, default, (step, _) => Sample($"step {step + 1}"));
            Assert.Equal(new TensorShape([1L, 3, Frames, Height, Width]), clip.Shape);
            Assert.Equal(DType.F32, clip.DType);
            ReadOnlySpan<float> values = clip.AsReadOnlySpan<float>();
            for (int i = 0; i < values.Length; i++)
                if (!float.IsFinite(values[i])) Assert.Fail($"Non-finite OKLab value at index {i}.");

            byte[][] rgb = VideoRgbFrames.FromOkLab(clip, sampling.Colours);
            Assert.Equal(Frames, rgb.Length);
            foreach (byte[] frame in rgb)
            {
                Assert.Equal(Width * Height * 3, frame.Length);
                output.WriteLine($"RGB SHA-256 {Convert.ToHexString(SHA256.HashData(frame))}");
                Assert.False(frame.AsSpan(3).SequenceEqual(frame.AsSpan(0, frame.Length - 3)), "Uniform RGB frame.");
            }
            Assert.False(rgb[0].AsSpan().SequenceEqual(rgb[1]), "Both frames are identical.");
            Sample($"decoded {Frames} frames at {Width}x{Height} with {values.Length} finite OKLab values");
        }
        finally
        {
            Sample("after disposal");
        }
        // Other tests may leave finalizers pending. Their buffers can disappear during this run.
        Assert.InRange(NativeBuffer.LiveBytes, 0L, baseline);

        void Sample(string phase)
        {
            process.Refresh();
            output.WriteLine($"{phase} elapsedMs={elapsed.ElapsedMilliseconds} workingSet={process.WorkingSet64} "
                + $"private={process.PrivateMemorySize64} processPeak={process.PeakWorkingSet64} nativeBuffers={NativeBuffer.LiveBytes}");
        }
    }
}
