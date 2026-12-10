using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The released MovieRoll DiT and its rolling sampler on CUDA, as the product runs them (the recipe's own DiT load: F16 weights, exact GEMMs, F32 block
/// attention), against MovieRoll's own distilled pipeline at <c>0b5f73e</c> run by <c>dump_movieroll_real_rollout.py</c> on the same seeded text features (F32,
/// TF32 off, torch SDPA in place of FlashAttention-3, KV cache stored in F32). Two facts:
/// <list type="bullet">
/// <item>every forward the reference ran is replayed on the engine with the reference's own window and timesteps (teacher forced, so one forward's error is not
/// inherited from the one before), and the velocity is compared by relative RMS;</item>
/// <item>the whole rollout is run on the engine with the reference's noise replayed in call order (chunk noise and context noise), and the clean latents are
/// compared by relative RMS over the clip and per latent frame.</item>
/// </list>
/// Environment: <c>MOVIEROLL_DIT_PATH</c> the released file, <c>MOVIEROLL_ROLLOUT_REF</c> the dumper's <c>rollout.safetensors</c>. Optional:
/// <c>MOVIEROLL_PARITY_WEIGHTS=f32</c> keeps the released F32 weights (no F16 cast; it also runs the exact F32 block attention), <c>MOVIEROLL_PARITY_ATTENTION_F32=1</c> runs the F32 attention with the F16 weights too (the product's default attention on CUDA is F16), <c>MOVIEROLL_PARITY_STREAM=1</c> loads the blocks per forward from the file
/// (<c>numerics.movieRollStreamBlocks</c>), <c>MOVIEROLL_PARITY_FORWARDS=n</c> runs only the first n recorded forwards, <c>MOVIEROLL_PARITY_ROLLOUT=0</c> skips the
/// rollout, <c>MOVIEROLL_PARITY_BOUND=x</c> replaces the forward bound. Skipped (reported, not passed)
/// when either is unset or no CUDA device opens.
/// <para>Bounds, from the measurements of 2026-12-03 on the RTX 3060 (17 frames, 480x272, seed 7; PARITY row). Teacher-forced forward, relative RMS: F32 weights on the
/// exact lane 3.3e-5 to 2.2e-4, bound <c>1e-3</c>; the product's F16 weights 5.7e-3 to 3.0e-2, bound <c>5e-2</c> (upstream's own bf16 differs from its F32 by 0.36 and 0.16
/// on the first two forwards, so the F16 lane is the closer one). Rollout: the sampler amplifies a small velocity difference by a large factor per step (the engine's F16
/// windows differ from the reference's by 1.4e-3, 8.4e-3, 4.5e-2, 9.6e-2 on successive forwards; the final latents by 0.125 with F32 weights and 0.56 with F16), so the
/// rollout is reported and only sanity-checked (relative RMS below 1: the output is not unrelated to the reference); it is not a parity bound. The parity assertion is the forwards.</para></summary>
[Trait("Category", "GpuIntegration")]
public sealed class MovieRollSamplerRealWeightsTests(ITestOutputHelper output)
{
    private const double ForwardBoundF32 = 1e-3;
    private const double ForwardBoundF16 = 5e-2;
    private const double RolloutSanityBound = 1.0;
    private const int Channels = 32;

    /// <summary>One fact for both comparisons: the DiT load is minutes of disk reads, so both run on one load.</summary>
    [CudaRealWeightsFact("MOVIEROLL_DIT_PATH", "MOVIEROLL_ROLLOUT_REF")]
    public void CudaForwardsMatchUpstream_RolloutIsReported()
    {
        using Run run = new(output);
        try
        {
            TeacherForcedForwards(run);
            if (Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_ROLLOUT") != "0") Rollout(run);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }

    /// <summary>The reference's whole recorded call sequence replayed in order on one engine cache (see <see cref="MovieRollSequenceReplay"/>): encode calls run on the recorded clean chunk, denoise calls
    /// over the engine's own cache are compared with the recorded velocity. This is where the cache, the sink trim, the packed RoPE positions and the drain-chunk windows meet the reference; the
    /// single-forward fact above only covers the first windows. Needs a recording made with <c>--keep-blocks</c>-era dumper (it writes <c>forward_i.encode</c>). Reports relative RMS per call
    /// and by bucket (first windows over an empty cache, windows over a non-empty cache, drain-chunk windows) and asserts every denoise against <c>MOVIEROLL_PARITY_BOUND</c> (default: F16 weights 5e-2, F32 1e-3).</summary>
    [CudaRealWeightsFact("MOVIEROLL_DIT_PATH", "MOVIEROLL_ROLLOUT_REF")]
    public void CudaMultiChunkReplayMatchesUpstream()
    {
        using Run run = new(output);
        try
        {
            bool f32 = string.Equals(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_WEIGHTS"), "f32", StringComparison.OrdinalIgnoreCase);
            double bound = double.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_BOUND"), System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double parsedBound) ? parsedBound : f32 ? ForwardBoundF32 : ForwardBoundF16;
            List<ReplayCall> calls = [];
            for (int i = 0; run.Reference.Weights.ContainsKey($"forward_{i:000}.window"); i++)
            {
                bool encode = run.Reference.Weights.TryGetValue($"forward_{i:000}.encode", out Tensor? frame);
                Tensor window = LatentChannels(run.Reference.Weights[$"forward_{i:000}.window"]);
                float[] timesteps = run.Reference.Weights[$"forward_{i:000}.t"].AsReadOnlySpan<float>().ToArray();
                calls.Add(new ReplayCall(encode, window, timesteps, encode ? (int)frame!.AsReadOnlySpan<float>()[0] : 0, encode ? null : run.Reference.Weights[$"forward_{i:000}.velocity"]));
            }
            Assert.Contains(calls, c => c.Encode);
            int chunks = ((int)run.Reference.Weights["latents"].Shape[2] - 1) / MovieRollRecipe.ChunkFrames;
            List<ReplayResult> results = run.Replay(calls);
            foreach (ReplayResult r in results)
                output.WriteLine(r.Encode
                    ? $"REPLAY {r.Index}: encode, cache held {r.CachedFramesBefore} frames, chunk {r.WindowFrames} frames"
                    : $"REPLAY {r.Index}: denoise round {r.DenoiseRound}, cache held {r.CachedFramesBefore} frames, window {r.WindowFrames} frames, relative RMS {r.RelativeRms:E3}, per latent frame {string.Join(" ", r.PerFrameRms!.Select(v => v.ToString("E1")))}");
            foreach (ReplayCall call in calls) call.Window.Dispose();

            List<ReplayResult> denoises = [.. results.Where(r => !r.Encode)];
            // Buckets: the first windows (empty cache), windows over a non-empty cache, and the drain-chunk rounds (rounds after the real chunks have been denoised, where the queue only drains).
            // One denoise per round: rounds 0..chunks-1 add a real chunk to the queue, the rounds after them only drain it (a tail chunk the size of the last real one).
            ReplayResult[] first = [.. denoises.Where(r => r.CachedFramesBefore == 0)];
            ReplayResult[] cached = [.. denoises.Where(r => r.CachedFramesBefore > 0 && r.DenoiseRound < chunks)];
            ReplayResult[] drain = [.. denoises.Where(r => r.CachedFramesBefore > 0 && r.DenoiseRound >= chunks)];
            foreach ((string name, ReplayResult[] bucket) in new[] { ("first windows (empty cache)", first), ("non-empty cache", cached), ("drain chunks", drain) })
                output.WriteLine(bucket.Length == 0
                    ? $"REPLAY BUCKET {name}: none"
                    : $"REPLAY BUCKET {name}: n={bucket.Length} max {bucket.Max(r => r.RelativeRms!.Value):E3} mean {bucket.Average(r => r.RelativeRms!.Value):E3} (bound {bound:E0})");
            // The late windows are the key ones: the last denoise of the real rounds (the cache at its fullest, the sink trim applied) and the last drain window.
            foreach (ReplayResult late in new[] { cached.LastOrDefault(), drain.LastOrDefault() }.Where(r => r is not null).Select(r => r!))
                output.WriteLine($"REPLAY LATE {late.Index}: round {late.DenoiseRound}, cache {late.CachedFramesBefore} frames, window {late.WindowFrames} frames, relative RMS {late.RelativeRms:E3}");
            Assert.Contains(denoises, r => r.CachedFramesBefore > 0);
            Assert.True(denoises.Max(r => r.RelativeRms!.Value) <= bound, $"worst replayed denoise relative RMS {denoises.Max(r => r.RelativeRms!.Value):E3} exceeds {bound:E0}.");
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }

    private void TeacherForcedForwards(Run run)
    {
        List<double> errors = [];
        int limit = int.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_FORWARDS"), out int parsedLimit) ? parsedLimit : int.MaxValue;
        bool f32 = string.Equals(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_WEIGHTS"), "f32", StringComparison.OrdinalIgnoreCase);
        double bound = double.TryParse(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_BOUND"), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double parsedBound) ? parsedBound : f32 ? ForwardBoundF32 : ForwardBoundF16;
        // The single-forward comparison runs over an empty cache, so it ends at the first call the reference made with a non-empty one: its first KV encode.
        for (int i = 0; i < limit && run.Reference.Weights.ContainsKey($"forward_{i:000}.window") && !run.Reference.Weights.ContainsKey($"forward_{i:000}.encode"); i++)
        {
            using Tensor window = LatentChannels(run.Reference.Weights[$"forward_{i:000}.window"]);
            float[] timesteps = [.. run.Reference.Weights[$"forward_{i:000}.t"].AsReadOnlySpan<float>().ToArray()];
            Tensor expected = run.Reference.Weights[$"forward_{i:000}.velocity"];
            using Tensor actual = run.Denoise(window, timesteps);
            double error = RelativeRms(expected.AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>());
            errors.Add(error);
            output.WriteLine($"FORWARD {i}: window {window.Shape} relative RMS {error:E3}");
        }
        if (limit == 0)
        {
            if (Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_ROLLOUT") == "0")
                throw new InvalidOperationException("MOVIEROLL_PARITY_FORWARDS=0 with MOVIEROLL_PARITY_ROLLOUT=0 compares nothing.");
            return;
        }
        Assert.NotEmpty(errors);
        Assert.True(errors.Max() <= bound, $"worst forward relative RMS {errors.Max():E3} exceeds {bound:E0}.");
    }

    private void Rollout(Run run)
    {
        using Tensor actual = run.Rollout();
        Tensor expected = run.Reference.Weights["latents"];
        Assert.Equal(expected.Shape, actual.Shape);
        double whole = RelativeRms(expected.AsReadOnlySpan<float>(), actual.AsReadOnlySpan<float>());
        int frames = (int)actual.Shape[2];
        int perFrame = (int)(actual.Shape[1] * actual.Shape[3] * actual.Shape[4]);
        List<double> perFrameErrors = [];
        for (int f = 0; f < frames; f++)
        {
            // Latents are [1, C, T, H, W]: frame f is a strided slice, so compare channel by channel and combine.
            double squares = 0, differences = 0;
            ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>();
            ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>();
            int plane = (int)(actual.Shape[3] * actual.Shape[4]);
            for (int c = 0; c < Channels; c++)
            {
                int start = (c * frames + f) * plane;
                for (int k = 0; k < plane; k++)
                {
                    double d = a[start + k] - e[start + k];
                    squares += (double)e[start + k] * e[start + k];
                    differences += d * d;
                }
            }
            perFrameErrors.Add(Math.Sqrt(differences / squares));
        }
        output.WriteLine($"ROLLOUT latents {actual.Shape}: relative RMS {whole:E3}; per latent frame max {perFrameErrors.Max():E3}, "
            + $"values {string.Join(" ", perFrameErrors.Select(v => v.ToString("E2")))} ({perFrame} values per frame)");
        Assert.True(whole <= RolloutSanityBound, $"rollout relative RMS {whole:E3} exceeds {RolloutSanityBound:E0}.");
    }

    /// <summary>The reference records the transformer's input, <c>[1, 65, F, H, W]</c>: the 32 latent channels, then the zero conditioning latents and the mask
    /// of the text-to-video layout. The engine adds those itself and takes the 32 latent channels. Asserts the rest is zero, so an image-to-video recording is not mistaken for one.</summary>
    private static Tensor LatentChannels(Tensor recorded)
    {
        long perChannel = recorded.Shape[2] * recorded.Shape[3] * recorded.Shape[4];
        ReadOnlySpan<float> all = recorded.AsReadOnlySpan<float>();
        foreach (float value in all[(int)(Channels * perChannel)..]) Assert.Equal(0f, value);
        Tensor window = new(new TensorShape([1L, Channels, recorded.Shape[2], recorded.Shape[3], recorded.Shape[4]]), DType.F32);
        all[..(int)(Channels * perChannel)].CopyTo(window.AsSpan<float>());
        return window;
    }

    private static double RelativeRms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double squares = 0, differences = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            squares += (double)expected[i] * expected[i];
            differences += d * d;
        }
        return Math.Sqrt(differences / squares);
    }

    /// <summary>The engine's DiT, backend and the reference file, placed the way the recipe and the pipeline place them.</summary>
    private sealed class Run : IDisposable
    {
        private readonly List<IDisposable> _loaders = [];
        private readonly ITestOutputHelper _output;
        private readonly IBackend _backend;
        private readonly HunyuanVideo15Dit _dit;
        private readonly Tensor _qwen;
        private readonly Tensor _byt5;
        private readonly int _latentHeight;
        private readonly int _latentWidth;
        private readonly long _headroomBytes;

        public Run(ITestOutputHelper output)
        {
            _output = output;
            string ditPath = Environment.GetEnvironmentVariable("MOVIEROLL_DIT_PATH")!;
            CheckpointSource reference = CheckpointSource.Open(Environment.GetEnvironmentVariable("MOVIEROLL_ROLLOUT_REF")!);
            _loaders.Add(reference);
            Reference = reference;
            _backend = GpuDevices.OpenCuda();
            _backend.CacheWeightCasts = false;
            if (Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_STREAM") == "1") KnobStore.Set(EngineKnobs.MovieRollStreamBlocks, true);
            // The product narrows the block attention to F16 on CUDA (numerics.movieRollAttentionF16, on by default). The F32-weights lane is the strict one (bound 1e-3), which F16 attention
            // fails by design, so it runs the exact F32 attention; MOVIEROLL_PARITY_ATTENTION_F32=1 does the same for the F16-weights lane.
            if (Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_ATTENTION_F32") == "1"
                || string.Equals(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_WEIGHTS"), "f32", StringComparison.OrdinalIgnoreCase))
                KnobStore.Set(EngineKnobs.MovieRollAttentionF16, false);
            bool halfCast = !string.Equals(Environment.GetEnvironmentVariable("MOVIEROLL_PARITY_WEIGHTS"), "f32", StringComparison.OrdinalIgnoreCase);
            CheckpointSource ditSource = CheckpointSource.Open(ditPath);
            _loaders.Add(ditSource);
            _dit = MovieRollRecipe.LoadDit(_backend, ditSource, HunyuanVideo15Config.Full, _loaders, out HunyuanVideo15BlockLoader? _, halfCast);
            _qwen = Reference.Weights["qwen"];
            _byt5 = Reference.Weights["byt5"];
            Tensor latents = Reference.Weights["latents"];
            _latentHeight = (int)latents.Shape[3];
            _latentWidth = (int)latents.Shape[4];
            // The streamer keeps this much free beside the resident blocks: the pipeline's own estimate for this clip (the window's activations, the F32 cache at its largest, the join) but never less than 6 GiB,
            // so a clip like 864x480 (a 34k-token window, 7 GB of cache) does not let the resident prefix take what the cache needs. The recording's frame count sizes the estimate.
            int chunks = ((int)latents.Shape[2] - 1) / MovieRollRecipe.ChunkFrames;
            MovieRollMemoryPlan.Estimate plan = MovieRollMemoryPlan.Plan(MovieRollRecipe.SamplerOptions(chunks), MovieRollRecipe.DenoisingSteps.Length, _dit.BlockCount,
                _latentHeight, _latentWidth, _dit.Config.HiddenSize, _dit.Config.MlpDim, DType.F32);
            _headroomBytes = Math.Max(6L << 30, plan.HeadroomBytes);
            _output.WriteLine($"MOVIEROLL headroom={_headroomBytes >> 20} MiB exactGemm={EngineKnobs.MovieRollExactGemm.Value} attentionF16={_dit.AllowF16Attention} streamBlocks={EngineKnobs.MovieRollStreamBlocks.Value} halfCast={halfCast}");
        }

        public CheckpointSource Reference { get; }

        /// <summary>One denoise forward over an empty cache, with the DiT's blocks placed as the pipeline places them.</summary>
        public Tensor Denoise(Tensor window, float[] frameTimesteps)
        {
            using MovieRollKvCache cache = new(_backend);
            cache.Init(_dit.StreamLayerNames(), _latentHeight, _latentWidth);
            if (_dit.StreamsBlockWeights)
            {
                _backend.PreloadWeights(_dit.EnumerateSharedWeights());
                return _dit.StreamDenoise(_backend, window, frameTimesteps, frameTimesteps[0], _qwen, _byt5, cache, MovieRollRecipe.FullHistoryBlocks);
            }
            BlockStreamingScope stream = BlockStreamingScope.Open(new BlockStreamingOptions
            {
                Backend = _backend, Denoiser = _dit, ModelName = "MovieRoll", HeadroomBytes = _headroomBytes,
            });
            try
            {
                return _dit.StreamDenoise(_backend, window, frameTimesteps, frameTimesteps[0], _qwen, _byt5, cache, MovieRollRecipe.FullHistoryBlocks);
            }
            finally
            {
                stream.Dispose();
                _backend.Sync();
            }
        }

        /// <summary>The recorded call sequence on one cache, each call inside the block placement as the pipeline places it.</summary>
        public List<ReplayResult> Replay(IReadOnlyList<ReplayCall> calls) =>
            MovieRollSequenceReplay.Run(_backend, _dit, calls, _qwen, _byt5, _latentHeight, _latentWidth, MovieRollRecipe.FullHistoryBlocks, Placed, RelativeRms);

        private Tensor? Placed(Func<Tensor?> call)
        {
            if (_dit.StreamsBlockWeights)
            {
                _backend.PreloadWeights(_dit.EnumerateSharedWeights());
                return call();
            }
            BlockStreamingScope stream = BlockStreamingScope.Open(new BlockStreamingOptions
            {
                Backend = _backend, Denoiser = _dit, ModelName = "MovieRoll", HeadroomBytes = _headroomBytes,
            });
            try
            {
                return call();
            }
            finally
            {
                stream.Dispose();
                _backend.Sync();
            }
        }

        /// <summary>The whole rollout through the pipeline, with the reference's noise replayed in call order.</summary>
        public Tensor Rollout()
        {
            Tensor latents = Reference.Weights["latents"];
            int totalFrames = (int)latents.Shape[2];
            int chunks = (totalFrames - 1) / MovieRollRecipe.ChunkFrames;
            MovieRollSamplerOptions options = MovieRollRecipe.SamplerOptions(chunks);
            int draw = 0;
            Tensor Noise(int frames)
            {
                Tensor recorded = Reference.Weights[$"noise_{draw++:000}"];
                Assert.Equal(frames, (int)recorded.Shape[2]);
                Tensor copy = new(recorded.Shape, DType.F32);
                recorded.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
                return copy;
            }
            using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
            int forward = 0;
            // Each forward's window against the reference's: the first is the noise itself, and each later one carries the Euler steps the engine took on its own velocities.
            void Observe(Tensor window, float[] timesteps)
            {
                string key = $"forward_{forward:000}.window";
                if (Reference.Weights.TryGetValue(key, out Tensor? recorded))
                {
                    long perChannel = recorded.Shape[2] * recorded.Shape[3] * recorded.Shape[4];
                    double squares = 0, differences = 0;
                    ReadOnlySpan<float> e = recorded.AsReadOnlySpan<float>();
                    ReadOnlySpan<float> a = window.AsReadOnlySpan<float>();
                    for (int i = 0; i < Channels * perChannel; i++)
                    {
                        double d = a[i] - e[i];
                        squares += (double)e[i] * e[i];
                        differences += d * d;
                    }
                    float[] expectedTimesteps = Reference.Weights[$"forward_{forward:000}.t"].AsReadOnlySpan<float>().ToArray();
                    double timestepError = expectedTimesteps.Zip(timesteps, (x, y) => Math.Abs(x - y)).Max();
                    _output.WriteLine($"WINDOW {forward}: relative RMS {Math.Sqrt(differences / squares):E3}, max timestep difference {timestepError:E2}");
                }
                forward++;
            }
            MovieRollPipeline pipeline = new(_backend, _dit, vae, MovieRollSchedule.Distilled(MovieRollRecipe.DenoisingSteps, MovieRollRecipe.DenoisingSteps.Length,
                MovieRollRecipe.TimestepShift)) { WindowObserver = Observe };
            Tensor result = pipeline.SampleLatents(options, _qwen, _byt5, null, null, _latentHeight, _latentWidth, Noise);
            Assert.Equal(Reference.Weights.Keys.Count(k => k.StartsWith("noise_", StringComparison.Ordinal)), draw);
            return result;
        }

        public void Dispose()
        {
            _dit.Dispose();
            _backend.Dispose();
            new CompositeDisposable([.. _loaders]).Dispose();
        }
    }
}
