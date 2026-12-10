using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Encoding;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>A whole video edit on the released 1.3B weights against ByteDance's sampler and diffusers' Wan VAE, from the same noise, text
/// features and source frames. Run <see cref="WriteTheInputs"/>, then <c>dump_bernini.py trajectory</c> on the file it wrote, then
/// <see cref="TheWholeEditMatchesTheReference"/> with <c>HARTSY_BERNINI_TRAJECTORY</c> set to the reference's file.
/// <para>Inputs: <c>HARTSY_BERNINI_WEIGHTS</c>, <c>HARTSY_WAN21_VAE</c>, <c>HARTSY_UMT5</c>, <c>HARTSY_BERNINI_CASE</c> (a reference case JSON
/// whose video sits beside it), <c>HARTSY_BERNINI_INPUTS</c> (the file to write), and the knobs below for the size.</para></summary>
[Trait("Category", "Integration")]
public sealed class BerniniTrajectoryTests(ITestOutputHelper output)
{
    private static readonly int LongEdge = Number("HARTSY_BERNINI_LONG_EDGE", 480), Frames = Number("HARTSY_BERNINI_FRAMES", 17),
        Steps = Number("HARTSY_BERNINI_STEPS", 20);

    private const int Seed = 42, Fps = 16;
    private const float TextScale = 4f;

    /// <summary>Runs on the CPU: both sides read these values, so where they were computed does not matter.</summary>
    [RealWeightsFact("HARTSY_WAN21_VAE", "HARTSY_UMT5", "HARTSY_BERNINI_CASE")]
    public void WriteTheInputs()
    {
        using CpuBackend backend = new();
        string casePath = Env("HARTSY_BERNINI_CASE");
        JsonElement test = JsonDocument.Parse(File.ReadAllText(casePath)).RootElement;
        string video = Path.Combine(Path.GetDirectoryName(casePath)!, Path.GetFileName(test.GetProperty("video").GetString()!));

        List<IDisposable> loaders = [];
        (T5TextEncoder umt5, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(Env("HARTSY_UMT5"), loaders);
        (Tensor prompt, Tensor negative) = VideoRecipeUtils.EncodeWeightedWanPrompts(backend, umt5, tokenizer, 4096,
            BerniniRequestRules.BuildPrompt(BerniniTask.VideoEdit, test.GetProperty("prompt").GetString()!), WanVideoRecipe.DefaultNegativePrompt);
        umt5.Dispose();
        foreach (IDisposable loader in loaders) loader.Dispose();

        using Tensor clip = WanVideoRecipePipeline.DecodeSource(new() { Data = File.ReadAllBytes(video), Format = "mp4" }, Fps, LongEdge, Frames, default);
        using Tensor noise = SeedGenerator.CreateNoise(new TensorShape([1L, 16, (clip.Shape[2] - 1) / 4 + 1, clip.Shape[3] / 8, clip.Shape[4] / 8]), Seed);

        string path = Environment.GetEnvironmentVariable("HARTSY_BERNINI_INPUTS") ?? throw new InvalidOperationException("Set HARTSY_BERNINI_INPUTS.");
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
        {
            ["prompt"] = prompt, ["negative"] = negative, ["clip"] = clip, ["noise"] = noise,
        });
        output.WriteLine($"wrote {path}: clip {clip.Shape}, noise {noise.Shape}");
        prompt.Dispose();
        negative.Dispose();
    }

    /// <summary>The VAE is causal, so the first latent frame depends on the first picture alone; a whole clip takes minutes here.</summary>
    [RealWeightsFact("HARTSY_WAN21_VAE", "HARTSY_BERNINI_TRAJECTORY")]
    public void TheFirstFrameEncodeMatchesDiffusersOnTheCpu()
    {
        using CpuBackend backend = new();
        using SafeTensorsLoader reference = new();
        reference.Load(Env("HARTSY_BERNINI_TRAJECTORY"));
        using Tensor clip = reference.GetTensor("clip"), source = reference.GetTensor("source");

        using Tensor firstPicture = Vae3dLayout.SliceFrames(clip, 0, 1), firstLatent = Vae3dLayout.SliceFrames(source, 0, 1);
        using Tensor encoded = EncodeWithTheEngine(backend, firstPicture);

        double error = RelativeRms(firstLatent, encoded);
        output.WriteLine($"first source latent on the CPU: {error:E2}");
        Assert.True(error <= 2e-2, $"source latent {error:E2}");
    }

    [Trait("Category", "GpuIntegration")]
    [CudaRealWeightsFact("HARTSY_BERNINI_WEIGHTS", "HARTSY_WAN21_VAE", "HARTSY_BERNINI_TRAJECTORY")]
    public void TheWholeEditMatchesTheReference()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using SafeTensorsLoader reference = new();
        reference.Load(Env("HARTSY_BERNINI_TRAJECTORY"));
        using Tensor prompt = reference.GetTensor("prompt"), negative = reference.GetTensor("negative"), noise = reference.GetTensor("noise");
        using Tensor source = reference.GetTensor("source"), clip = reference.GetTensor("clip");
        using Tensor expected = reference.GetTensor("latent"), expectedPixels = reference.GetTensor("pixels");
        using Tensor engineSource = EncodeWithTheEngine(backend, clip);
        double encode = RelativeRms(source, engineSource);
        output.WriteLine($"source latent, engine encoder against diffusers': {encode:E2}");

        using CheckpointSource checkpoint = CheckpointSource.Open(Env("HARTSY_BERNINI_WEIGHTS"));
        Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(checkpoint.Weights, checkpoint.Header.Metadata).Transformer;
        WanVideoConfig config = WanConfigDetector.Detect(weights);
        using WanVideoTransformer transformer = new(config);
        transformer.LoadWeights(weights);
        using WanVideoPipeline pipeline = new(backend, transformer, vae: null!, config);
        using Tensor latent = pipeline.DenoiseInContext(prompt, negative, noise.To(noise.Device), new VideoGenerationRequest
        {
            Prompt = "", CfgScale = TextScale, Width = (int)noise.Shape[4] * 8, Height = (int)noise.Shape[3] * 8, Steps = Steps, FlowShift = 5f,
        }, BerniniRequestRules.BuildGuidance(BerniniTask.VideoEdit, [source], [], TextScale));
        double denoise = RelativeRms(expected, latent);
        output.WriteLine($"latent after {Steps} steps: {denoise:E2}");
        for (int frame = 0; frame < latent.Shape[2]; frame++)
            output.WriteLine($"  latent frame {frame}: {FrameRms(expected, latent, frame):E2}");

        backend.FreeWeights(transformer.EnumerateWeights());
        using Tensor pixels = WithVae(vae =>
        {
            Wan21VaeDecoder decoder = new(computeDtype: DType.BF16);
            decoder.LoadWeights(vae);
            Tensor decoded = decoder.Decode(backend, expected);
            backend.Sync();
            backend.FreeWeights(decoder.EnumerateWeights());
            return decoded;
        });
        double psnr = Psnr(expectedPixels, pixels);
        output.WriteLine($"the reference's latent, BF16 engine decode against diffusers' F32: {psnr:F1} dB");
        Assert.True(encode <= 2e-2, $"source latent {encode:E2}");
        Assert.True(denoise <= 3e-2, $"final latent {denoise:E2}");   // 1.1e-2 on an RTX 3060
        Assert.True(psnr >= 40, $"decode {psnr:F1} dB");
    }

    private static string Env(string name) => Environment.GetEnvironmentVariable(name)!;

    private static int Number(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out int value) ? value : fallback;

    private static Tensor EncodeWithTheEngine(IBackend backend, Tensor clip) => WithVae(vae =>
    {
        Wan21VaeEncoder encoder = new();
        encoder.LoadWeights(vae);
        Tensor encoded = encoder.Encode(backend, clip);
        backend.Sync();
        backend.FreeWeights(encoder.EnumerateWeights());
        return encoded;
    });

    private static Tensor WithVae(Func<Dictionary<string, Tensor>, Tensor> run)
    {
        (Dictionary<string, Tensor> weights, CheckpointSource source) = LanceCheckpointConverter.LoadVae(Env("HARTSY_WAN21_VAE"));
        List<IDisposable> owned = [source];
        try
        {
            Tensor result = run(TensorCasts.EnsureF32(weights, owned));   // as the engine's recipes load it
            _ = result.AsReadOnlySpan<float>().Length;                    // read back before the weights go
            return result;
        }
        finally
        {
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
        }
    }

    private static double RelativeRms(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        return Rms(expected.AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>(), _ => true);
    }

    private static double FrameRms(Tensor expected, Tensor actual, int frame)
    {
        int frames = (int)expected.Shape[2], plane = (int)(expected.Shape[3] * expected.Shape[4]);
        return Rms(expected.AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>(), i => i / plane % frames == frame);
    }

    private static double Rms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, Func<int, bool> keep)
    {
        double error = 0, power = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            if (!keep(i)) continue;
            double delta = (double)actual[i] - expected[i];
            error += delta * delta;
            power += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(error / power);
    }

    private static double Psnr(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        double error = 0;
        for (int i = 0; i < e.Length; i++)
        {
            double delta = Math.Clamp(a[i], -1f, 1f) - Math.Clamp(e[i], -1f, 1f);
            error += delta * delta;
        }
        return 10 * Math.Log10(4 / (error / e.Length));
    }
}
