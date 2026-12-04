using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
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
            Backend.FreeWeights(_dit.EnumerateWeights());
            // The RoPE tables are cached on the device between forwards; kept past the denoise they would sit beside the decode and in the next request's plan.
            _dit.ReleaseRopeTables(Backend);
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

    /// <summary>The decode's live activations as a multiple of the largest one (one latent frame's last level): the decoder holds many at once (a resnet's input, its conv outputs, the norms, the
    /// residual, the level before). Measured on 2026-12-03 with the engine's own allocator accounting (RTX 3060, real decoder, a 3-latent-frame decode): the pool-used peak was 16.1 times the
    /// largest activation at 480x272 chunk 1 (4,098 MiB over 255 MiB), 14.6 at chunk 2 and 14.2 at 640x384 chunk 1 (6,816 MiB over 480 MiB): 14.2 to 16.1, and it did not grow with the chunk on
    /// that decode, so 16 is the figure used (the chunk the pipeline picks is 1 from 480x272 up). An earlier 11 came from a whole-card reading at 864x480 chunk 2 on a 4090 (about 10.9 times the
    /// chunk's activations, 21.6 GiB held with the pool's reserve counted), a different base: it stays as the evidence that chunk 2 does not fit a 24 GB card at 864x480, and the pipeline
    /// does not pick it. The guard compares the device's TOTAL memory: there is no process-budget API to read here (the engine only detects, after the fact, that Windows is paging, and says so
    /// in its log), so on a Windows card the process gets about two thirds of the total and a clip that passes can still page: a 640x384 decode on a 12 GiB card passed this arithmetic
    /// (11 GiB of 12) and took 1,262 s.</summary>
    internal const int DecodeLiveActivationMultiple = 16;

    /// <summary>The device bytes a decode at this latent grid needs: the decoder's weights plus <see cref="DecodeLiveActivationMultiple"/> largest activations of the chunk the pipeline picks.</summary>
    internal static long DecodeDeviceBytes(long decoderWeightBytes, long activationBytesPerLatentFrame, int chunkFrames) =>
        decoderWeightBytes + DecodeLiveActivationMultiple * activationBytesPerLatentFrame * chunkFrames;

    /// <summary>Why a decode at <paramref name="width"/> x <paramref name="height"/> cannot run on a device of <paramref name="totalDeviceBytes"/>, or null when it can or when the
    /// device reports no memory (the CPU backend, an unreadable device). Compared with the device's total, not its free memory: a driver may page the rest, and what is free now says
    /// little about what is free once the DiT is freed, so only a clip that cannot fit even an empty card is refused.</summary>
    internal static string? DecodeRefusal(long decoderWeightBytes, long activationBytesPerLatentFrame, int chunkFrames, long totalDeviceBytes, int width, int height)
    {
        if (totalDeviceBytes <= 0) return null;
        long need = DecodeDeviceBytes(decoderWeightBytes, activationBytesPerLatentFrame, chunkFrames);
        if (need <= totalDeviceBytes) return null;
        // The largest area that fits, at this clip's aspect ratio and in multiples of 16: weights + multiple x (bytes per output pixel) x pixels <= total.
        double bytesPerPixel = activationBytesPerLatentFrame / (double)Math.Max(1L, (long)width * height);
        double maxPixels = Math.Max(0, totalDeviceBytes - decoderWeightBytes) / (DecodeLiveActivationMultiple * bytesPerPixel);
        double scale = Math.Sqrt(maxPixels / ((double)width * height));
        int exampleWidth = Math.Max(16, (int)(width * scale) / 16 * 16), exampleHeight = Math.Max(16, (int)(height * scale) / 16 * 16);
        return $"MovieRoll cannot decode a {width}x{height} clip on this device: the decode needs about {need >> 20} MiB (the VAE decoder's {decoderWeightBytes >> 20} MiB of weights "
            + $"plus about {DecodeLiveActivationMultiple} times the largest activation of one latent frame, {activationBytesPerLatentFrame >> 20} MiB at this size) and the device has "
            + $"{totalDeviceBytes >> 20} MiB. The largest size it decodes is about {maxPixels / 1e6:F1} megapixels, for example {exampleWidth}x{exampleHeight} at this aspect ratio. "
            + "Request a smaller size.";
    }

    /// <summary>Refuses, before any text encoding or sampling, a clip whose decode cannot fit the device (see <see cref="DecodeRefusal"/>); a request that would otherwise sample for minutes
    /// and fail at the end fails in seconds. Does nothing on a backend that reports no device memory.</summary>
    public void RequireDecodeFits(int latentHeight, int latentWidth)
    {
        long total = Backend.GetVramInfo().TotalBytes;
        if (total <= 0) return;
        long weights = 0;
        foreach (Tensor weight in _vae.EnumerateWeights()) weights += weight.DType.ComputeByteCount(weight.ElementCount);
        long perFrame = _vae.LargestActivationBytesPerLatentFrame(latentHeight, latentWidth);
        int chunk = _vae.ChunkFramesFor(latentHeight, latentWidth, DecodeActivationBytes);
        int compression = _vae.Config.SpatialCompression;
        string? refusal = DecodeRefusal(weights, perFrame, chunk, total, latentWidth * compression, latentHeight * compression);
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
            Backend.FreeWeights(_dit.EnumerateSharedWeights());
            _dit.ReleaseRopeTables(Backend);
        }
    }

    /// <summary>Frees what an earlier generation left on the device that the denoise does not use, so the plan (the KV cache type and the resident prefix) reads the
    /// same free memory on every run of one instance: the VAE decoder's weights, which the decode places and a profile that keeps models resident
    /// (<c>vram.keepModels</c>, the default) leaves on the card (3,324 MiB for the released decoder, F32), then the allocator pool. Measured on the 4090 through
    /// SwarmUI: the second generation of the default clip read 3,432 MB less free memory after the shared weights than the first, chose an F16 cache instead of
    /// F32 and produced a different clip from the same seed. The decode places the decoder again (a host-to-device copy).</summary>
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
        Logs.Info($"[MovieRollPipeline] Device memory {when}: {DescribeDeviceMemory(usage)}.");
    }

    /// <summary>One reading as a log fragment, in MiB; a figure the backend does not report is left out.</summary>
    internal static string DescribeDeviceMemory(DeviceMemoryUsage usage)
    {
        string text = $"free {usage.FreeBytes >> 20} MiB of {usage.TotalBytes >> 20} MiB";
        if (usage.PoolReservedBytes >= 0) text += $", pool reserved {usage.PoolReservedBytes >> 20} MiB (used {usage.PoolUsedBytes >> 20} MiB)";
        if (usage.WeightBytes >= 0) text += $", weights {usage.WeightBytes >> 20} MiB";
        if (usage.ActivationBytes >= 0) text += $", activations {usage.ActivationBytes >> 20} MiB";
        return text;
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
        RequireDecodeFits(latentHeight, latentWidth);
        try
        {
            long sampleStart = Stopwatch.GetTimestamp();
            // With diagnostics.profile on, the per-op table is windowed: reset at the start of sampling and written at its end (`<profileOut>.sampling`), then again for
            // the decode (`<profileOut>.decode`), so one run separates the load, the sampling and the decode. Off, nothing is called.
            using Tensor latents = Profiled(Backend, "sampling",
                () => SampleLatents(options, qwen, byt5, negativeQwen, negativeByt5, latentHeight, latentWidth, noise));
            Logs.Info($"[MovieRollPipeline] Sampling took {Stopwatch.GetElapsedTime(sampleStart).TotalSeconds:F1} s.");
            // The DiT's weights, the streamed window and the KV cache are freed by now, but on the resident-prefix path their buffers sit in the allocator pool,
            // which counts them as used: the decode's large allocations then fail once and recover only through the allocator's out-of-memory retry. Returning
            // them to the driver here gives the decode the memory its guard (RequireDecodeFits) assumed.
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
            // The VAE's weights are placed for the decode and released after it, as the VRAM profile allows: a profile that keeps models resident keeps them.
            _vaeResidency.Preload();
            try
            {
                int chunk = _vae.ChunkFramesFor((int)unscaled.Shape[3], (int)unscaled.Shape[4], DecodeActivationBytes);
                LogDeviceMemory("at the start of the decode (decoder weights placed)");
                Tensor frames = Profiled(Backend, "decode", () => _vae.Decode(Backend, unscaled, chunk));
                Backend.Sync();
                Logs.Info($"[MovieRollPipeline] VAE decode took {Stopwatch.GetElapsedTime(decodeStart).TotalSeconds:F1} s.");
                return frames;
            }
            finally
            {
                Backend.Sync();
                _vaeResidency.Release();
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
