using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;


namespace HartsyInference.Diffusion.Tests;

/// <summary>Real-weight check on CUDA: the released MovieRoll DiT, two generations through one <see cref="MovieRollPipeline"/> on one loaded DiT, with
/// the latents written to disk. <c>MOVIEROLL_MODE</c> is <c>streamed</c> (the loader owns the blocks) or <c>resident</c> (the whole F16 DiT loaded,
/// as the engine's resident path does). <c>MOVIEROLL_OUT</c> is the output directory (gen1.bin, gen2.bin, progress.log). <c>MOVIEROLL_REF</c>, when
/// set, is a gen1.bin of the other mode whose relative RMS and maximum absolute difference are logged. The latent grid is <c>MOVIEROLL_LATENT_HW</c>
/// square (default 8); the sampler constants are the engine recipe's. Skipped unless <c>MOVIEROLL_DIT_PATH</c> names the file and a CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MovieRollRealWeightsLoopTests
{
    private const int Channels = 32;

    [CudaRealWeightsFact("MOVIEROLL_DIT_PATH")]
    public void TwoGenerationsOnOneLoadedDit()
    {
        string dit = Environment.GetEnvironmentVariable("MOVIEROLL_DIT_PATH")!;
        string mode = Environment.GetEnvironmentVariable("MOVIEROLL_MODE") ?? "streamed";
        string outDir = Environment.GetEnvironmentVariable("MOVIEROLL_OUT") ?? throw new InvalidOperationException("MOVIEROLL_OUT must name the output directory.");
        int hw = int.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_LATENT_HW"), out int parsed) ? parsed : 8;
        Directory.CreateDirectory(outDir);
        string log = Path.Combine(outDir, "progress.log");
        void Log(string line) => File.AppendAllText(log, $"{DateTime.Now:HH:mm:ss} {line}{Environment.NewLine}");

        HunyuanVideo15Config config = HunyuanVideo15Config.Full;
        using CheckpointSource checkpoint = CheckpointSource.Open(dit);
        using IBackend backend = GpuDevices.OpenCuda();
        using HunyuanVideo15Vae vae = new();
        using HunyuanVideo15Dit dit15 = new(config);
        HunyuanVideo15BlockLoader? loader = null;
        Stopwatch load = Stopwatch.StartNew();
        if (mode == "streamed")
        {
            // The CUDA cast sources, as the engine recipe passes them.
            loader = HunyuanVideo15BlockLoader.FromCheckpoint(dit15, config, backend, checkpoint, [DType.BF16, DType.F32]);
            loader.LoadShared();
            dit15.LoadBlock = loader.LoadBlock;
            dit15.UnloadBlock = loader.UnloadBlock;
        }
        else
        {
            Dictionary<string, Tensor> converted = HunyuanVideo15CheckpointConverter.Convert(
                new Dictionary<string, Tensor>(checkpoint.Weights, StringComparer.Ordinal), config.NumBlocks, config.HiddenSize);
            foreach (string key in converted.Keys.ToList())
            {
                if (converted[key].DType == DType.F32 || converted[key].DType == DType.BF16) converted[key] = converted[key].CastTo(DType.F16);
            }
            dit15.LoadWeights(converted);
        }
        Log($"mode {mode}: DiT ready in {load.Elapsed.TotalSeconds:F1} s");

        MovieRollSchedule schedule = MovieRollSchedule.Distilled([1000, 800, 600, 400, 200], 5, 5.0);
        MovieRollPipeline pipeline = new(backend, dit15, vae, schedule);
        // The engine recipe's sampler constants for 17 frames: one chunk, first five latent frames, then four.
        MovieRollSamplerOptions options = new()
        {
            ChunkFrames = 4, FirstChunkFrames = 5, NumChunks = 1, FullHistoryBlocks = 6, ContextNoise = 0.15f,
            KvRecomputeEnabled = true, KvRecomputeThreshold = 18, KvRecomputeRecentK = 3, Cfg = null,
        };
        Random textRng = new(3);
        using Tensor qwen = RandomTensor(textRng, 1, 64, 3584);
        using Tensor byt5 = RandomTensor(textRng, 1, 16, 1472);

        for (int generation = 1; generation <= 2; generation++)
        {
            Random noiseRng = new(7);
            Func<int, Tensor> noise = frames => RandomTensor(noiseRng, 1, Channels, frames, hw, hw);
            Stopwatch watch = Stopwatch.StartNew();
            using Tensor latents = pipeline.SampleLatents(options, qwen, byt5, null, null, hw, hw, noise);
            Log($"generation {generation}: {watch.Elapsed.TotalSeconds:F1} s, latents {latents.Shape}");
            WriteFloats(Path.Combine(outDir, $"gen{generation}.bin"), latents);
            if (loader is not null)
            {
                Log($"generation {generation}: LoadedBlock={loader.LoadedBlock} BlockLoads={loader.BlockLoads} BlockReleases={loader.BlockReleases} " +
                    $"HeldBlockTensors={loader.LoadedBlockTensorCount}");
            }
            if (generation == 1) Thread.Sleep(TimeSpan.FromSeconds(20));
        }

        string? reference = Environment.GetEnvironmentVariable("MOVIEROLL_REF");
        if (!string.IsNullOrEmpty(reference) && File.Exists(reference))
        {
            float[] a = ReadFloats(Path.Combine(outDir, "gen1.bin"));
            float[] b = ReadFloats(reference);
            double se = 0, sr = 0, maxAbs = 0;
            for (int i = 0; i < a.Length; i++)
            {
                double d = a[i] - b[i];
                se += d * d;
                sr += (double)b[i] * b[i];
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
            }
            Log($"vs reference {Path.GetFileName(reference)}: relative RMS {Math.Sqrt(se / sr):E3}, max abs diff {maxAbs:E3}, elements {a.Length}");
        }

        loader?.Dispose();
    }

    private static Tensor RandomTensor(Random rng, params long[] dims)
    {
        Tensor tensor = new(new TensorShape(dims), DType.F32);
        foreach (ref float v in tensor.AsSpan<float>()) v = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        return tensor;
    }

    private static void WriteFloats(string path, Tensor tensor)
    {
        using FileStream stream = File.Create(path);
        using BinaryWriter writer = new(stream);
        foreach (float v in tensor.AsReadOnlySpan<float>()) writer.Write(v);
    }

    private static float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
