using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MovieRoll pipeline on the tiny DiT. <c>SyntheticSmoke</c>: the checks are wiring (the pipeline's latents equal the sampler's on the same
/// noise, a rerun with the same seed is identical, and the decode of the scaled latents matches a hand decode on a 4-channel tiny VAE), not parity.
/// Parity for the sampler loop is in <see cref="MovieRollRollingParityTests"/>.</summary>
[Trait("Category", "SyntheticSmoke")]
[Collection(MovieRollGenerateCollection.Name)]
public sealed class MovieRollPipelineTests(ITestOutputHelper output)
{
    private const int Channels = 4;
    private const int Height = 2;
    private const int Width = 3;
    private const int Blocks = 2;
    private const int Hidden = 32;

    private static readonly MovieRollSamplerOptions Options = new()
    {
        ChunkFrames = 1, FirstChunkFrames = 2, NumChunks = 5, FullHistoryBlocks = 1, ContextNoise = 0.05f,
        KvRecomputeEnabled = true, KvRecomputeThreshold = 3, KvRecomputeRecentK = 1, Cfg = new MovieRollCfg(1f, 4f),
    };

    [Fact]
    public void SampleLatentsMatchesTheSamplerOnTheSameNoise()
    {
        using Fixture fixture = new();
        using MovieRollPipeline pipeline = fixture.Pipeline();
        using Tensor latents = pipeline.SampleLatents(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width,
            SeededNoise(7));

        Assert.Equal(new TensorShape([1L, Channels, 6, Height, Width]), latents.Shape);
        using Tensor direct = fixture.DirectSample(SeededNoise(7));
        Assert.Equal(direct.Shape, latents.Shape);
        ReadOnlySpan<float> a = latents.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = direct.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i]);
    }

    [Fact]
    public void SameSeedGivesTheSameLatents()
    {
        using Fixture fixture = new();
        using MovieRollPipeline pipeline = fixture.Pipeline();
        using Tensor first = pipeline.SampleLatents(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width,
            SeededNoise(11));
        using Tensor second = pipeline.SampleLatents(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width,
            SeededNoise(11));
        ReadOnlySpan<float> a = first.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = second.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i]);
    }

    [Fact]
    public void GenerateDecodesTheSampledLatentsOnTheDitBackend()
    {
        // A 4-channel tiny VAE (dump_hy15_vae_tiny.py --latent 4) matches the tiny DiT. The scaling factor is 2, so the unscale is exercised.
        using Fixture fixture = new();
        using SafeTensorsLoader vaeWeights = new();
        vaeWeights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_vae_tiny_z4.safetensors"));
        HunyuanVideo15VaeConfig config = new()
        {
            LatentChannels = Channels, BlockOutChannels = [4, 8, 16, 32, 32], LayersPerBlock = 2,
            SpatialCompression = 16, TemporalCompression = 4, ScalingFactor = 2f,
        };
        HunyuanVideo15Vae vae = new(config);
        vae.LoadWeights(vaeWeights.GetAllTensors()
            .Where(pair => pair.Key.StartsWith("encoder.", StringComparison.Ordinal) || pair.Key.StartsWith("decoder.", StringComparison.Ordinal))
            .ToDictionary(pair => pair.Key, pair => pair.Value));
        using MovieRollPipeline pipeline = new(fixture.Backend, fixture.Dit, vae, MovieRollSchedule.Base(4, 2, 5.0));

        using Tensor frames = pipeline.Generate(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width,
            SeededNoise(7));
        // 6 latent frames decode to 4 * (6 - 1) + 1 = 21 frames; each latent pixel is 16 x 16.
        Assert.Equal(new TensorShape([1L, 3, 21, Height * 16, Width * 16]), frames.Shape);

        // The same decode by hand: sampler latents, divided by the scaling factor, then the VAE.
        using Tensor latents = fixture.DirectSample(SeededNoise(7));
        using Tensor scaled = new(latents.Shape, DType.F32);
        fixture.Backend.Scale(scaled, latents, 1f / config.ScalingFactor);
        using Tensor expected = vae.Decode(fixture.Backend, scaled);
        ReadOnlySpan<float> a = frames.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = expected.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i]);
    }

    [Fact]
    public void GenerateWritesTheSampledLatentsWhenTheDumpKnobIsSet()
    {
        string path = Path.Combine(Path.GetTempPath(), $"movieroll-latents-{Guid.NewGuid():N}", "latents.safetensors");
        try
        {
            KnobStore.Set(EngineKnobs.MovieRollDumpLatents, path);
            using Fixture fixture = new();
            using SafeTensorsLoader vaeWeights = new();
            vaeWeights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_vae_tiny_z4.safetensors"));
            HunyuanVideo15VaeConfig config = new()
            {
                LatentChannels = Channels, BlockOutChannels = [4, 8, 16, 32, 32], LayersPerBlock = 2,
                SpatialCompression = 16, TemporalCompression = 4, ScalingFactor = 2f,
            };
            HunyuanVideo15Vae vae = new(config);
            vae.LoadWeights(vaeWeights.GetAllTensors()
                .Where(pair => pair.Key.StartsWith("encoder.", StringComparison.Ordinal) || pair.Key.StartsWith("decoder.", StringComparison.Ordinal))
                .ToDictionary(pair => pair.Key, pair => pair.Value));
            using MovieRollPipeline pipeline = new(fixture.Backend, fixture.Dit, vae, MovieRollSchedule.Base(4, 2, 5.0));

            using Tensor frames = pipeline.Generate(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width, SeededNoise(7));

            using SafeTensorsLoader written = new();
            written.Load(path);
            using Tensor dumped = written.GetTensor("latents");
            using Tensor direct = fixture.DirectSample(SeededNoise(7));
            Assert.Equal(direct.Shape, dumped.Shape);
            ReadOnlySpan<float> a = dumped.AsReadOnlySpan<float>();
            ReadOnlySpan<float> b = direct.AsReadOnlySpan<float>();
            for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i]);
        }
        finally
        {
            KnobStore.ResetOverrides();
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Theory]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(23)]
    public void AnF16KvRolloutStaysNearTheF32KvRolloutThroughTrimsAndRecomputes(long seed)
    {
        // Options: five chunks, whole-history block 0 and a sink-recent block 1, a recompute at three cached chunks, CFG: the cache is updated, trimmed, adopted and
        // read at every kind of step.
        using Fixture fixture = new();
        using Tensor wide = fixture.DirectSample(SeededNoise(seed));
        using Tensor narrow = fixture.DirectSample(SeededNoise(seed), DType.F16);

        double relative = RelativeRms(wide, narrow);
        output.WriteLine($"KV_F16 seed {seed}: relative RMS of the F16-KV rollout against the F32-KV rollout {relative:E3} (latents {wide.Shape}, RMS {Rms(wide):E3})");
        Assert.Equal(wide.Shape, narrow.Shape);
        Assert.True(relative <= F16KvRolloutBound, $"relative RMS {relative:E3} exceeds {F16KvRolloutBound:E0}.");
        Assert.True(relative > 0, "the two caches differ in their stored bits, so identical latents would mean the F16 cache is not in use");
    }

    /// <summary>The bound on the relative RMS of the clean latents of the whole rolling run (tiny DiT, CPU, F32 weights, 5 chunks, a recompute, CFG) between an
    /// F16-KV cache and an F32-KV cache on the same noise. Measured 2026-12-03 on seeds 7, 11 and 23: 5.66e-6, 6.09e-6 and 5.60e-6 (one F16 rounding of a stored value is
    /// 2^-11 = 4.9e-4 relative; the rollout averages it over every value a window attends); the bound is 5e-5, about eight times the worst. The tiny
    /// config says the cache is read back right at every kind of step; it does not measure the released model, whose rollout amplifies a small difference
    /// (the F16 weights alone move the final latents by 0.56, PARITY_VERIFICATION.md), so a real-weight comparison is a separate run.</summary>
    private const double F16KvRolloutBound = 5e-5;

    private static double Rms(Tensor tensor)
    {
        double sum = 0;
        foreach (float x in tensor.AsReadOnlySpan<float>()) sum += (double)x * x;
        return Math.Sqrt(sum / tensor.ElementCount);
    }

    private static double RelativeRms(Tensor reference, Tensor actual)
    {
        ReadOnlySpan<float> a = reference.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = actual.AsReadOnlySpan<float>();
        double diff = 0, norm = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            diff += d * d;
            norm += (double)a[i] * a[i];
        }
        return Math.Sqrt(diff / norm);
    }

    [Fact]
    public void ThePipelineStoresF16KvWhenAskedAndMatchesTheSamplerOnAnF16Cache()
    {
        using Fixture fixture = new();
        using MovieRollPipeline pipeline = new(fixture.Backend, fixture.Dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0),
            kvStorage: DType.F16);
        using Tensor latents = pipeline.SampleLatents(Options, fixture.Qwen, fixture.ByT5, fixture.NegativeQwen, fixture.NegativeByt5, Height, Width, SeededNoise(7));

        using Tensor direct = fixture.DirectSample(SeededNoise(7), DType.F16);
        ReadOnlySpan<float> a = latents.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = direct.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i]);
    }

    /// <summary>Draws the same noise sequence for a seed: each call takes the next seed, so the sampler's draws are reproducible.</summary>
    private static Func<int, Tensor> SeededNoise(long seed)
    {
        long next = seed;
        return frames => TorchCompatibleNoise.Randn(new TensorShape([1L, Channels, frames, Height, Width]), next++);
    }

    private static HunyuanVideo15Config TinyConfig() => new()
    {
        NumBlocks = Blocks, HiddenSize = Hidden, NumHeads = 2, LatentChannels = Channels, TextDim = 24, ByT5Dim = 16, RopeAxesDim = [4, 6, 6],
    };

    private sealed class Fixture : IDisposable
    {
        public Fixture()
        {
            Weights = new SafeTensorsLoader();
            Weights.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_dit_tiny.safetensors"));
            Backend = new CpuBackend();
            Dit = new HunyuanVideo15Dit(TinyConfig());
            Dit.LoadWeights(HunyuanVideo15CheckpointConverter.Convert(
                Weights.GetAllTensors()
                    .Where(pair => !pair.Key.StartsWith("ref.", StringComparison.Ordinal) && !pair.Key.StartsWith("in.", StringComparison.Ordinal)
                        && !pair.Key.StartsWith("win.", StringComparison.Ordinal) && !pair.Key.StartsWith("rec.", StringComparison.Ordinal))
                    .ToDictionary(pair => pair.Key, pair => pair.Value),
                Blocks, Hidden));
            Qwen = Weights.GetTensor("in.qwen");
            ByT5 = Weights.GetTensor("in.byt5");
            // The prompt features are the fixture's; the negative prompt is a fixed random pair, as in the transcription's CFG run.
            Random random = new(77);
            NegativeQwen = RandomTensor(random, Qwen);
            NegativeByt5 = RandomTensor(random, ByT5);
        }

        public SafeTensorsLoader Weights { get; }
        public CpuBackend Backend { get; }
        public HunyuanVideo15Dit Dit { get; }
        public Tensor Qwen { get; }
        public Tensor ByT5 { get; }
        public Tensor NegativeQwen { get; }
        public Tensor NegativeByt5 { get; }

        public MovieRollPipeline Pipeline() => new(Backend, Dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default),
            MovieRollSchedule.Base(4, 2, 5.0));

        /// <summary>The sampler on its own with the same inputs, to compare the pipeline's latents against.</summary>
        public Tensor DirectSample(Func<int, Tensor> noise, DType? storage = null)
        {
            using MovieRollKvCache cache = new(Backend, long.MaxValue, storage ?? DType.F32);
            cache.Init(Dit.StreamLayerNames(), Height, Width);
            MovieRollSampler sampler = new(Backend, Dit, MovieRollSchedule.Base(4, 2, 5.0));
            return sampler.Sample(cache, Options, Qwen, ByT5, NegativeQwen, NegativeByt5, noise);
        }

        private static Tensor RandomTensor(Random random, Tensor like)
        {
            Tensor tensor = new(like.Shape, DType.F32);
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
            return tensor;
        }

        public void Dispose()
        {
            Dit.Dispose();
            Backend.Dispose();
            Weights.Dispose();
        }
    }
}
