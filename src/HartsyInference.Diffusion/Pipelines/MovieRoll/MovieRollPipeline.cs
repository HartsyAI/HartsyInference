using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Pipelines.MovieRoll;

/// <summary>MovieRoll for one prompt, from text features to frames: the rolling sampler over the latent grid, then the unscale by the VAE's
/// scaling factor and the VAE decode. The DiT and the VAE are shared resources the caller owns and loads; the pipeline owns only the
/// per-run KV cache it creates. Text features come in as the encoders' outputs, so this class has no tokenizer or encoder.
/// The sampler, the schedule and the decode are each covered by their own tests; this composition is checked on the tiny config.</summary>
public sealed class MovieRollPipeline : DiffusionPipelineBase
{
    private readonly HunyuanVideo15Dit _dit;
    private readonly HunyuanVideo15Vae _vae;
    private readonly ResidentWeights _vaeResidency;
    private readonly MovieRollSchedule _schedule;
    private readonly long _kvByteBudget;
    private readonly IStreamingWeightCache? _poolCache;
    private readonly bool _trimEachStep;
    private readonly DType? _kvStorage;

    /// <summary>Called with each forward's window and per-frame timesteps (see <see cref="MovieRollSampler.WindowObserver"/>); null does nothing.</summary>
    public Action<Tensor, float[]>? WindowObserver { get; init; }

    /// <summary>The engine can also observe pressure on the physical card behind a process budget.</summary>
    internal Func<IBackend, long, long>? ConstrainFree { get; init; }

    /// <summary>The largest single decoder activation the VAE decode may hold, in bytes: the decode runs in as few latent-frame chunks as keep the last
    /// level's activation under it (a whole-clip decode when the clip fits). Measured on the RTX 3060 (released VAE, 17 frames at 480x272, whole-card peak):
    /// whole clip 7,990 MiB and 42.5 s, chunks of two latent frames 8,929 MiB and 16.6 s, chunks of one 7,123 MiB and 13.9 s; the second size crosses the
    /// 8 GiB the driver gives the process and spills. 256 MiB is one latent frame at 480x272 and above.</summary>
    internal const long DecodeActivationBytes = 256L << 20;

    /// <param name="kvByteBudget">The most K and V bytes a run may hold in its cache; <see cref="long.MaxValue"/> means unbounded.
    /// A run that would exceed it is refused before any write.</param>
    /// <param name="poolCache">The streaming cache whose stream-ordered pool is drained after a streamed run; null uses the backend's own
    /// <see cref="IBackend.StreamingCache"/>. Passing a cache is for tests that count the drains.</param>
    /// <param name="trimEachStep">True (the default) drains the pool after each denoising step of a streamed run, as the engine's streaming scope does;
    /// false drains only after the run and after the decode. The false setting is for tests that tell the drains apart.</param>
    /// <param name="kvStorage">The cache's element type (F32 or F16); null takes <c>vram.movieRollKv</c>, whose default chooses by the card (see <see cref="MovieRollMemoryPlan.ChooseKvStorage"/>).</param>
    public MovieRollPipeline(IBackend backend, HunyuanVideo15Dit dit, HunyuanVideo15Vae vae, MovieRollSchedule schedule, long kvByteBudget = long.MaxValue,
        IStreamingWeightCache? poolCache = null, bool trimEachStep = true, DType? kvStorage = null)
        : base(backend)
    {
        _dit = dit ?? throw new ArgumentNullException(nameof(dit));
        _vae = vae ?? throw new ArgumentNullException(nameof(vae));
        _vaeResidency = new ResidentWeights(backend, () => _vae.EnumerateWeights());
        _schedule = schedule ?? throw new ArgumentNullException(nameof(schedule));
        _trimEachStep = trimEachStep;
        if (kvByteBudget <= 0) throw new ArgumentOutOfRangeException(nameof(kvByteBudget), kvByteBudget, "The K and V budget is positive.");
        _kvByteBudget = kvByteBudget;
        _poolCache = poolCache;
        _kvStorage = kvStorage;
    }

    /// <summary>Runs the rolling sampler over the latent grid and returns the clean latents <c>[1, C, T, H, W]</c>, owned by the caller. <paramref name="noise"/>
    /// draws a latent <c>[1, C, frames, latentHeight, latentWidth]</c> for each chunk and each context-noise pass, in call order (see <see cref="MovieRollSampler.Sample"/>).</summary>
    public Tensor SampleLatents(MovieRollSamplerOptions options, Tensor qwen, Tensor? byt5, Tensor? negativeQwen, Tensor? negativeByt5,
        int latentHeight, int latentWidth, Func<int, Tensor> noise)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(noise);
        if (latentHeight <= 0) throw new ArgumentOutOfRangeException(nameof(latentHeight), "The latent height is positive.");
        if (latentWidth <= 0) throw new ArgumentOutOfRangeException(nameof(latentWidth), "The latent width is positive.");
        ReleaseBeforeDenoise();
        LogDeviceMemory("before the denoise plan");

        if (_dit.StreamsBlockWeights)
        {
            // The pool is drained here, after SampleStreamed has freed the KV cache, so the cache's own buffers are returned too.
            try
            {
                return SampleStreamed(options, qwen, byt5, negativeQwen, negativeByt5, latentHeight, latentWidth, noise);
            }
            finally
            {
                ReleaseStreamedPool();
            }
        }

        // The headroom is what this clip needs beside the DiT (the window's activations and the KV cache at its largest), not a flat margin: the
        // F32 cache alone is 14 GB at the default 864x480 and 81 frames, so a flat margin let the resident prefix take the memory the cache then needed.
        // The cache's element type is chosen first (F16 when the F32 cache would push DiT blocks off the card), since it sets the cache's size.
        MovieRollMemoryPlan.Estimate memory = PlanMemory(options, latentHeight, latentWidth, ditStreamsFromTheLoader: false);
        using MovieRollKvCache cache = new(Backend, _kvByteBudget, memory.KvStorage);
        cache.Init(_dit.StreamLayerNames(), latentHeight, latentWidth);
        // The DiT's blocks stream through BlockStreamingScope on a backend with a streaming cache, as the HunyuanVideo pipeline does: the shared
        // weights and a resident prefix are preloaded, and the rest of the blocks are staged one at a time as the forward reaches them. A backend
        // without a streaming cache preloads the whole DiT here.
        BlockStreamingScope stream = BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = Backend,
            Denoiser = _dit,
            ModelName = "MovieRoll",
            HeadroomBytes = memory.HeadroomBytes,
            // Kept free beyond the headroom only when a block streams: a DiT that fits beside the headroom holds no window.
            StreamingWindowBytes = StreamingWindow.Bytes(_dit, BlockStreamingOptions.DefaultPrefetchAhead),
        });
        try
        {
            MovieRollSampler sampler = new(Backend, _dit, _schedule) { StepCompleted = stream.EndStep, WindowObserver = WindowObserver };
            return sampler.Sample(cache, options, qwen, byt5, negativeQwen, negativeByt5, noise);
        }
        finally
        {
            // Unhooks the streamer and evicts its window, then finishes the device work that reads the DiT before its weights are released.
            stream.Dispose();
            Backend.Sync();
            // Kept, the cached RoPE tables would sit beside the decode and in the next request's plan.
            try
            {
                _dit.ReleaseRopeTables(Backend);
            }
            finally
            {
                Backend.FreeWeights(_dit.EnumerateWeights());
            }
        }
    }

    /// <summary>Writes the sampled latents as safetensors (<c>diagnostics.movieRollDumpLatents</c>, key <c>latents</c>), the file the decode fact reads.</summary>
    private static void DumpLatents(string path, Tensor latents)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>(StringComparer.Ordinal) { ["latents"] = latents });
        Logs.Info($"[MovieRollPipeline] Wrote the sampled latents {latents.Shape} to {path}.");
    }

    /// <summary>Runs <paramref name="body"/>; with <c>diagnostics.profile</c> on, the backend's per-op profile is reset first and written afterwards under
    /// <paramref name="label"/> (<c>IBackend.DumpOpProfile</c>: <c>&lt;diagnostics.profileOut&gt;.&lt;label&gt;</c>), with a device sync on each side so the window holds only this
    /// body's work. Profile off: the body alone, no backend call.</summary>
    internal static T Profiled<T>(IBackend backend, string label, Func<T> body)
    {
        if (!EngineKnobs.Profile.Value) return body();
        backend.Sync();
        backend.ResetOpProfile();
        try
        {
            return body();
        }
        finally
        {
            backend.Sync();
            backend.DumpOpProfile(label);
        }
    }

    private (long Total, long Resident) DecoderWeights(bool checkResidency)
    {
        long total = 0, resident = 0;
        foreach (Tensor weight in _vae.EnumerateWeights())
        {
            long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
            total = checked(total + bytes);
            if (checkResidency && Backend.IsWeightResident(weight)) resident = checked(resident + bytes);
        }
        return (total, resident);
    }

    /// <summary>Recheck after the denoiser and its cache have drained and before uploading the VAE.</summary>
    private MovieRollDecodeLease PlanDecodeChunk(int height, int width, int frames, MovieRollSamplerOptions options, out long resident)
    {
        resident = 0;
        int preferred = Math.Min(frames, _vae.ChunkFramesFor(height, width, DecodeActivationBytes));
        if (!Backend.Device.IsGpu) return new(preferred);
        DeviceMemoryUsage usage = Backend.GetDeviceMemoryUsage();
        if (ConstrainFree is not null) usage = usage with { FreeBytes = ConstrainFree(Backend, usage.FreeBytes) };
        long reserve = VramPolicyRegistry.Resolve(Backend).HeadroomBytes ?? 0;
        if (MovieRollDecodePlan.LiveRoom(usage, reserve, options.DecodeLimitBytes) is not long room)
        {
            Logs.Warning($"[MovieRoll] Free VRAM is unknown on {Backend.DeviceKey}. Decoding one latent frame at a time.");
            return new(1);
        }
        (long total, resident) = DecoderWeights(checkResidency: true);
        MovieRollDecodePlan plan = MovieRollDecodePlan.For(_vae, total, height, width, frames).Limit(options.DecodeLimitBytes, resident);
        return options.ReserveDecode?.Invoke(plan, room) ?? new MovieRollDecodeLease(plan.RequireChunk(room, Backend.DeviceKey));
    }

    /// <summary>Checks the minimum decode at this resolution. Generation additionally accounts for the actual clip length.</summary>
    public void RequireDecodeFits(int latentHeight, int latentWidth) => RequireDecodeFits(latentHeight, latentWidth, null);

    internal void RequireDecodeFits(int latentHeight, int latentWidth, MovieRollSamplerOptions? options)
    {
        int frames = options?.OutputLatentFrames ?? 1;
        // Splitting the temporal convolution never shortens the keys visible to the last query.
        HunyuanVideo15VaeShuffle.RequireFrameAttention(_vae.Config.BlockOutChannels[^1], frames, checked(latentHeight * latentWidth));
        (long free, long total) = Backend.GetVramInfo();
        if (!Backend.Device.IsGpu && total <= 0) return;
        long reserve = VramPolicyRegistry.Resolve(Backend).HeadroomBytes ?? 0;
        MovieRollDecodePlan.RequireReadings(free, total, reserve, options?.DecodeLimitBytes);
        if (total <= 0) return;
        string? refusal = MovieRollDecodePlan.Refusal(_vae, DecoderWeights(checkResidency: false).Total, latentHeight, latentWidth,
            frames, total, reserve, options?.DecodeLimitBytes);
        if (refusal is not null) throw new NotSupportedException(refusal);
    }

    /// <summary>The run's memory estimate with its KV cache type chosen, logged. The F32 estimate decides whether F16 is needed (<see cref="MovieRollMemoryPlan.ChooseKvStorage"/>);
    /// the estimate returned is for the chosen type.</summary>
    private MovieRollMemoryPlan.Estimate PlanMemory(MovieRollSamplerOptions options, int latentHeight, int latentWidth, bool ditStreamsFromTheLoader)
    {
        int window = _schedule.WindowSize, blocks = _dit.BlockCount, hidden = _dit.Config.HiddenSize, mlp = _dit.Config.MlpDim;
        MovieRollMemoryPlan.Estimate f32 = MovieRollMemoryPlan.Plan(options, window, blocks, latentHeight, latentWidth, hidden, mlp, DType.F32);
        DType storage;
        string why;
        if (_kvStorage is DType forced)
        {
            storage = forced;
            why = "set by the caller";
        }
        else
        {
            string? setting = EngineKnobs.MovieRollKv.Value;
            bool auto = string.IsNullOrEmpty(setting) || string.Equals(setting, "auto", StringComparison.OrdinalIgnoreCase);
            // Only auto reads the card, and only where blocks can stream (a backend with a streaming cache; the CPU backend keeps F32). The reading is the
            // streaming scope's own (shared weights placed, pool trimmed), so a request gets the same choice whatever the pool held from earlier runs.
            long freeAfterShared = auto && Backend.StreamingCache is not null ? MovieRollMemoryPlan.FreeAfterShared(Backend, _dit.EnumerateSharedWeights()) : 0;
            // The DiT's blocks beside the headroom: the average block and every block as a resident candidate, or the widest block in flight when a loader feeds them.
            long blockBytes = 0;
            int residentBlocks = 0;
            if (freeAfterShared > 0)
            {
                if (ditStreamsFromTheLoader)
                {
                    blockBytes = StreamingWindow.WidestBlockBytes(_dit);
                }
                else
                {
                    for (int i = 0; i < blocks; i++) blockBytes += _dit.GetBlock(i).EstimatedWeightBytes;
                    blockBytes /= Math.Max(1, blocks);
                    residentBlocks = blocks;
                }
            }
            storage = MovieRollMemoryPlan.ChooseKvStorage(setting, f32, freeAfterShared, blockBytes, residentBlocks);
            why = auto ? "auto" : $"vram.movieRollKv={setting}";
        }
        MovieRollMemoryPlan.Estimate memory = storage == DType.F32 ? f32 : MovieRollMemoryPlan.Plan(options, window, blocks, latentHeight, latentWidth, hidden, mlp, storage);
        Logs.Info($"[MovieRollPipeline] Memory estimate: window {memory.PeakWindowFrames} latent frames {memory.ActivationBytes >> 20} MiB of activations, "
            + $"KV cache {memory.KvBytes >> 20} MiB in {memory.KvStorage} ({why}; {memory.PeakCachedFrames} frames in the whole-history blocks), "
            + $"one-layer join {memory.ConcatBytes >> 20} MiB; headroom {memory.HeadroomBytes >> 20} MiB.");
        return memory;
    }

    /// <summary>The streamed run: the loader owns the blocks, so only the shared weights are resident, and the KV cache is freed when this returns.</summary>
    private Tensor SampleStreamed(MovieRollSamplerOptions options, Tensor qwen, Tensor? byt5, Tensor? negativeQwen, Tensor? negativeByt5,
        int latentHeight, int latentWidth, Func<int, Tensor> noise)
    {
        MovieRollMemoryPlan.Estimate memory = PlanMemory(options, latentHeight, latentWidth, ditStreamsFromTheLoader: true);
        using MovieRollKvCache cache = new(Backend, _kvByteBudget, memory.KvStorage);
        cache.Init(_dit.StreamLayerNames(), latentHeight, latentWidth);
        // A loader owns the blocks' weights: it loads each block before that block's forward and releases it after, freeing the device copy in
        // the same step. Only the shared weights are resident for the run, so no streaming scope manages the blocks.
        Backend.PreloadWeights(_dit.EnumerateSharedWeights());
        try
        {
            // The pool keeps freed block buffers warm (vram.mempoolKeep, on by default); the engine's streaming scope trims it after each step
            // (BlockStreamingOptions.PerStepTrim). This path has no scope, so it trims after each step too.
            long stepStart = Stopwatch.GetTimestamp();
            int step = 0;
            MovieRollSampler sampler = new(Backend, _dit, _schedule)
            {
                WindowObserver = WindowObserver,
                StepCompleted = () =>
                {
                    Backend.Sync();
                    Logs.Info($"[MovieRollPipeline] Denoise step {++step}: {Stopwatch.GetElapsedTime(stepStart).TotalSeconds:F1} s.");
                    if (_trimEachStep) ReleaseStreamedPool();
                    stepStart = Stopwatch.GetTimestamp();
                },
            };
            return sampler.Sample(cache, options, qwen, byt5, negativeQwen, negativeByt5, noise);
        }
        finally
        {
            Backend.Sync();
            try
            {
                _dit.ReleaseRopeTables(Backend);
            }
            finally
            {
                Backend.FreeWeights(_dit.EnumerateSharedWeights());
            }
        }
    }

    /// <summary>Frees a VAE decoder still resident (the decode releases it, so only after a decode that did not finish its release) and trims the pool, so every
    /// generation of one instance plans its KV cache type and resident prefix on the same free memory, and so the same output for a seed.</summary>
    private void ReleaseBeforeDenoise()
    {
        if (_vaeResidency.IsResident)
        {
            Backend.Sync();
            _vaeResidency.Release(force: true);
        }
        Backend.TrimMemoryPool();
    }

    /// <summary>Logs the device's memory at <paramref name="when"/>, after a sync so stream-ordered frees have landed: what the driver reports free and the
    /// allocator pool's, the weights' and the activations' shares. Nothing on a backend that reports no device memory.</summary>
    private void LogDeviceMemory(string when)
    {
        DeviceMemoryUsage usage = Backend.GetDeviceMemoryUsage();
        if (usage.TotalBytes <= 0) return;
        Backend.Sync();
        usage = Backend.GetDeviceMemoryUsage();
        Logs.Info($"[MovieRollPipeline] Device memory {when}: {usage.Describe()}.");
    }

    /// <summary>Returns the device memory the streamed blocks freed to the stream-ordered pool, so the card holds only what is live.</summary>
    private void ReleaseStreamedPool() => (_poolCache ?? Backend.StreamingCache)?.DrainAndReleasePool();

    /// <summary>Samples, unscales and decodes one clip to frames <c>[1, 3, T', 16·H, 16·W]</c> owned by the caller. Same noise contract as <see cref="SampleLatents"/>.</summary>
    public Tensor Generate(MovieRollSamplerOptions options, Tensor qwen, Tensor? byt5, Tensor? negativeQwen, Tensor? negativeByt5,
        int latentHeight, int latentWidth, Func<int, Tensor> noise)
    {
        // The latents come from the DiT's backend, and Scale and Decode run on it too. A separate VAE backend would need a host hop between
        // the two, which this pipeline does not do yet, so it is refused rather than silently ignored.
        if (!ReferenceEquals(VaeBackend, Backend))
            throw new NotSupportedException("MovieRollPipeline decodes on the DiT backend only; a separate VaeBackend is not wired.");
        RequireDecodeFits(latentHeight, latentWidth, options);
        try
        {
            long sampleStart = Stopwatch.GetTimestamp();
            // With diagnostics.profile on, the per-op table is windowed: reset at the start of sampling and written at its end (`<profileOut>.sampling`), then again for
            // the decode (`<profileOut>.decode`), so one run separates the load, the sampling and the decode. Off, nothing is called.
            using Tensor latents = Profiled(Backend, "sampling",
                () => SampleLatents(options, qwen, byt5, negativeQwen, negativeByt5, latentHeight, latentWidth, noise));
            Logs.Info($"[MovieRollPipeline] Sampling took {Stopwatch.GetElapsedTime(sampleStart).TotalSeconds:F1} s.");
            // The denoise's freed buffers are still reserved by the pool; the decode's guard assumes them returned.
            Backend.Sync();
            Backend.TrimMemoryPool();
            if (EngineKnobs.MovieRollDumpLatents.Value is { Length: > 0 } dumpPath) DumpLatents(dumpPath, latents);
            long decodeStart = Stopwatch.GetTimestamp();
            // The host's available memory at the start of the decode, so a slow decode carries its own explanation: a decode measured at 364 s against 24 s on a PC with 1 to 2 GB free paged.
            if (HostMemoryInfo.AvailableBytes() is long hostAvailable)
                Logs.Info($"[MovieRollPipeline] Host memory available at the start of the decode: {hostAvailable >> 20} MB.");
            // The decoder takes the latent already divided by the scaling factor (movieroll_pipeline.py:decode_latents, latents / scaling_factor).
            using Tensor unscaled = new(latents.Shape, DType.F32);
            Backend.Scale(unscaled, latents, 1f / _vae.Config.ScalingFactor);
            // The decoder is placed for the decode and released after it even when vram.keepModels is on: re-uploading it is cheaper than holding it.
            int height = (int)unscaled.Shape[3], width = (int)unscaled.Shape[4], count = (int)unscaled.Shape[2];
            using MovieRollDecodeLease decode = PlanDecodeChunk(height, width, count, options, out long resident);
            if (decode.Chunk < Math.Min(count, _vae.ChunkFramesFor(height, width, DecodeActivationBytes)))
                Logs.Warning($"[MovieRoll] The VRAM budget limits VAE decode to {decode.Chunk} latent frames per chunk. Output length is unchanged.");
            _vaeResidency.Preload();
            try
            {
                // A successful preload can still skip or evict weights. Retire only the observed gain.
                decode.Uploaded?.Invoke(Math.Max(0, DecoderWeights(checkResidency: true).Resident - resident));
                LogDeviceMemory("at the start of the decode (decoder weights placed)");
                Tensor frames = Profiled(Backend, "decode", () => _vae.Decode(Backend, unscaled, decode.Chunk));
                Backend.Sync();
                Logs.Info($"[MovieRollPipeline] VAE decode took {Stopwatch.GetElapsedTime(decodeStart).TotalSeconds:F1} s.");
                return frames;
            }
            finally
            {
                Backend.Sync();
                _vaeResidency.Release(force: true);
            }
        }
        finally
        {
            // After the decode: the decoder's own buffers are in the pool too, so the drain follows it.
            if (_dit.StreamsBlockWeights) ReleaseStreamedPool();
        }
    }

    /// <inheritdoc/>
    protected override void DisposeCore()
    {
        // The DiT, VAE and schedule are shared and stay alive; the pipeline holds no state between runs.
    }
}
