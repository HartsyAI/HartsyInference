using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>A constructed Duo pipeline driven against the native <see cref="VideoRequest"/>. Each generation reads one run folder
/// (shared and per-block Intent rows, noise, and the reference as encoded rows or a portrait; a portrait may come with the request instead),
/// encodes a portrait with the video VAE's encoder, runs a fresh <see cref="DuoSession"/> with a sliding clean-block history,
/// and returns the 24 fps frames with their 32 kHz stereo audio. The prompt and the seed are not used: the folder holds the condition and
/// the noise. Takes ownership of the transformer and every disposable it is given.</summary>
public sealed partial class DuoRecipePipeline : IVideoRecipePipeline
{
    /// <summary><see cref="VideoRequest.Extra"/> key for the run folder (see <see cref="DuoRunFiles"/>). Required.</summary>
    public const string RunFolderKey = "DuoRunFolder";

    /// <summary><see cref="VideoRequest.Extra"/> key for the history window in frames, counting the current block; -1 keeps all history.
    /// The history is held in F32 on the backend, so this bounds its memory.</summary>
    public const string WindowFramesKey = "DuoWindowFrames";

    /// <summary>Upstream's sliding-window option default: seven clean 17-frame blocks of history behind the current one. Its demo runtime
    /// passes 238.</summary>
    public const int DefaultWindowFrames = 144;

    private readonly IBackend _backend;
    private readonly MiniMaxH3Transformer _transformer;
    private readonly MiniMaxH3Config _config;
    private readonly DuoCodecs _codecs;
    private readonly long _ditResidentBytes;
    private readonly bool _distilled;
    private readonly IReadOnlyList<IDisposable> _owned;
    private readonly ResidentWeights _dit;
    private readonly ResidentWeights _videoCodec;
    private readonly ResidentWeights _audioCodec;
    private readonly long _largestDitWeightBytes;
    private int _videoDecoderPlacements;
    private int _disposed;

    /// <param name="ditResidentBytes">What the resident DiT needs beside the history: its weights and the activation reserve.</param>
    internal DuoRecipePipeline(IBackend backend, MiniMaxH3Transformer transformer, MiniMaxH3Config config, DuoCodecs codecs,
        long ditResidentBytes, IReadOnlyList<IDisposable> owned, bool distilled = false)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _transformer = transformer ?? throw new ArgumentNullException(nameof(transformer));
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _codecs = codecs ?? throw new ArgumentNullException(nameof(codecs));
        _ditResidentBytes = ditResidentBytes;
        _distilled = distilled;
        _owned = owned ?? throw new ArgumentNullException(nameof(owned));
        _dit = new ResidentWeights(_backend, _transformer.EnumerateWeights);
        // The largest single upload of a streamed DiT: each operation uploads the one weight it reads (a fused projection is one tensor).
        _largestDitWeightBytes = _transformer.EnumerateWeights().Select(w => w.DType.ComputeByteCount(w.ElementCount)).DefaultIfEmpty().Max();
        _videoCodec = new ResidentWeights(_backend, _codecs.VideoWeights);
        _audioCodec = new ResidentWeights(_backend, _codecs.AudioWeights);
    }

    /// <summary>The DiT this pipeline runs, for tests that inspect what it holds.</summary>
    internal MiniMaxH3Transformer Transformer => _transformer;

    /// <inheritdoc/>
    public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(settings);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancel.ThrowIfCancellationRequested();
        DuoRunInput input = DuoRunInput.Read(request, settings, _config, _distilled);
        // A streamed DiT's weights promoted to resident copies would fill the card the history and the commit need, unplanned.
        using IDisposable unpromoted = (KnobProfileScope.Current ?? KnobProfile.Create("duo")).With(EngineKnobs.NoAutopromote, true).Push();
        // Pooled frees of an earlier run do not count as free until the pool is trimmed.
        _backend.TrimMemoryPool();
        DeviceMemoryUsage memory = _backend.GetDeviceMemoryUsage();
        DuoMemoryPlan plan = input.RequireMemory(_config, _codecs, settings.Width, settings.Height, _backend, memory)
            with { StreamedDitUploadBytes = _largestDitWeightBytes };
        DuoDecoderDecision decoder = DecideDecoder(plan, DuoMemoryPlan.Available(memory));
        DuoDecoderPlacement placement = decoder.Placement;
        Logs.Info($"[Duo] Memory plan at {settings.Width}x{settings.Height}: {plan.Describe(decoder)}; device {memory.Describe()}.");
        int totalSteps = input.Sample.Blocks.Count * input.Run.Steps;
        Logs.Info($"[Duo] {input.Sample.Blocks.Count} blocks, {input.Run.Steps} steps each, {input.CacheRows} history rows; "
            + "the prompt and seed are unused (Intent rows and noise come from the run folder).");

        try
        {
            // Encoded before this run's preloads and the history allocation, and its weights freed straight after; a DiT kept from an earlier run may still be resident.
            DuoRun run = input.Portrait is { } portrait
                ? input.Run with { ReferenceVideo = EncodeReference(portrait, settings, input.Sample.Reference.VideoRows) }
                : input.Run;
            // The DiT the placement was decided with: a DiT kept from an earlier run counts as resident, since it already takes its share.
            if (decoder.DitResident)
            {
                TryPreload(_dit, "DiT");
            }
            using DuoStreamCache cache = new(_backend, _config.NumLayers,
                _config.NumAttentionHeads * _config.AttentionHeadDim, input.CacheRows);
            using DuoVideoStreamDecoder video = _codecs.Video(_backend);
            using DuoAudioStreamDecoder audio = _codecs.Audio(_backend);
            DecoderRun decoders = new(placement);
            DuoSession session = new(_transformer, _backend, _config, input.Sample, DuoRopePolicy.New, cache, video, audio,
                kind => DecodeScope(kind, decoders), () => ReleaseResidentDecoder(decoders));
            Action<int>? onStep = progress is null
                ? null
                : done => progress.Report(new StepPreview { Step = done, TotalSteps = totalSteps });
            DuoOutput output = session.Run(run, onStep, cancel);
            return Result(output, request, settings);
        }
        catch (OutOfVramException)
        {
            // The engine frees all device memory after this, so the DiT is no longer held and the next run runs the fit test again.
            _dit.Release(force: true);
            throw;
        }
        finally
        {
            EndRun(_videoCodec, _codecs.VideoWeights, force: true);
            EndRun(_audioCodec, _codecs.AudioWeights, force: true);
            EndRun(_dit, _transformer.EnumerateWeights);
        }
    }

    /// <summary>The reference rows of <paramref name="portrait"/>: fitted to the output size and encoded as upstream does (see
    /// <see cref="DuoReferenceImage"/>). The encoder's device copies are freed afterwards, since it runs once per generation.</summary>
    private float[] EncodeReference(ImageData portrait, VideoEffectiveSettings settings, int rows) =>
        EncodeReference(portrait, settings.Width, settings.Height, rows);

    private float[] EncodeReference(ImageData portrait, int width, int height, int rows)
    {
        MiniMaxH3VideoVaeEncoder encoder = _codecs.ReferenceEncoder
            ?? throw new NotSupportedException("This release's video VAE file carries no encoder, so a portrait cannot be encoded; give the run "
                + "folder encoded reference rows (referenceVideo) instead.");
        Stopwatch watch = Stopwatch.StartNew();
        try
        {
            byte[] fitted = DuoReferenceImage.Fit(portrait.Rgb, portrait.Width, portrait.Height, width, height);
            float[] encoded = DuoReferenceImage.EncodeRows(_backend, encoder, fitted, width, height, _config);
            if (encoded.Length != rows * _config.VideoPatchDim)
            {
                throw new InvalidOperationException($"The reference encoded to {encoded.Length / _config.VideoPatchDim} rows; the layout has {rows}.");
            }
            Logs.Info($"[Duo] Reference: {portrait.Width}x{portrait.Height} portrait fitted to {width}x{height} and encoded "
                + $"to {rows} rows in {watch.ElapsedMilliseconds} ms.");
            return encoded;
        }
        finally
        {
            _backend.Sync();
            _backend.FreeWeights(encoder.EnumerateWeights());
        }
    }

    /// <summary>Opens one decoder call: a streamed DiT's weights and the pool are cleared, then that decoder's weights are placed when the plan says
    /// they fit and no placement of it failed earlier in the run, whatever the VRAM profile says. A video decoder the run keeps resident
    /// (<see cref="DuoDecoderPlacement.Resident"/>) is placed at its first call and kept; otherwise the call frees it, so neither the denoise nor
    /// the other decoder holds it.</summary>
    private IDisposable DecodeScope(DuoCodecKind kind, DecoderRun run)
    {
        _backend.Sync();
        if (!_dit.IsResident)
        {
            _backend.FreeWeights(_transformer.EnumerateWeights());
        }
        _backend.TrimMemoryPool();
        try
        {
            long start = Stopwatch.GetTimestamp();
            bool kept = Codec(kind).IsResident;
            if (!kept && run.Placement != DuoDecoderPlacement.Streamed && !run.Unplaceable.Contains(kind))
            {
                if (TryPreload(Codec(kind), $"{kind} codec"))
                {
                    if (kind == DuoCodecKind.Video)
                    {
                        Interlocked.Increment(ref _videoDecoderPlacements);
                    }
                }
                else
                {
                    // A decoder whose placement ran out of memory is not placed again in this run: the next attempt fails the same way.
                    run.Unplaceable.Add(kind);
                    Logs.Warning($"[Duo] The {kind} decoder is not placed again in this run; its later calls upload their weights per operation.");
                }
            }
            string weights = kept ? "kept resident"
                : Codec(kind).IsResident ? $"placed in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms" : "uploaded per operation";
            Logs.Info($"[Duo] Device memory at a {kind} decode (weights {weights}): {_backend.GetDeviceMemoryUsage().Describe()}.");
        }
        catch
        {
            EndDecode(kind, run);
            throw;
        }
        return new DecodeEnd(this, kind, run);
    }

    /// <summary>The end of a <see cref="DecodeScope"/>: the decoder's weights leave the device, by name when they were not placed, since CUDA makes
    /// a weight resident the second time an op uploads it. A video decoder the run keeps resident stays.</summary>
    private void EndDecode(DuoCodecKind kind, DecoderRun run)
    {
        _backend.Sync();
        ResidentWeights codec = Codec(kind);
        if (kind == DuoCodecKind.Video && run.Placement == DuoDecoderPlacement.Resident && codec.IsResident)
        {
            _backend.TrimMemoryPool();
            return;
        }
        if (codec.IsResident)
        {
            codec.Release(force: true);
        }
        else
        {
            _backend.FreeWeights(_codecs.WeightsOf(kind));
        }
        _backend.TrimMemoryPool();
    }

    private ResidentWeights Codec(DuoCodecKind kind) => kind == DuoCodecKind.Video ? _videoCodec : _audioCodec;

    /// <summary>Video decoder placements so far, for tests: one for a run that keeps it resident, one per decode call otherwise.</summary>
    internal int VideoDecoderPlacements => Volatile.Read(ref _videoDecoderPlacements);

    /// <summary>The memory plan a run of <paramref name="request"/> makes, before the fit test (tests size a device from it).</summary>
    internal DuoMemoryPlan MemoryPlan(VideoRequest request, VideoEffectiveSettings settings) =>
        DuoMemoryPlan.For(DuoRunInput.Read(request, settings, _config, _distilled), _config, _codecs, settings.Width, settings.Height, _backend)
            with { StreamedDitUploadBytes = _largestDitWeightBytes };

    /// <summary>Where a run keeps its video decoder (<see cref="DuoMemoryPlan.Decide"/>). Resident is chosen automatically only on CUDA, whose
    /// memory figure is the driver's; <see cref="EngineKnobs.DuoDecoderPlacement"/> forces per call, or allows resident on other backends. The
    /// DiT's residency is decided with it, from one free-memory reading, so a decoder kept resident never makes a DiT that would stay resident
    /// stream, and the run preloads the DiT the decision counted.</summary>
    private DuoDecoderDecision DecideDecoder(DuoMemoryPlan plan, long? available)
    {
        (long ditFree, _) = _backend.GetVramInfo();
        string? mode = EngineKnobs.DuoDecoderPlacement.Value;
        bool perCall = string.Equals(mode, "per-call", StringComparison.OrdinalIgnoreCase);
        bool allowed = !perCall && (_backend.Device.IsCuda || string.Equals(mode, "resident", StringComparison.OrdinalIgnoreCase));
        string why = perCall ? "vram.duoDecoderPlacement=per-call"
            : $"resident is chosen automatically only on CUDA, and this is {_backend.Device} (vram.duoDecoderPlacement=resident allows it)";
        DuoDecoderDecision decision = plan.Decide(available, allowed, why, peak => _dit.IsResident || DitFits(ditFree, peak));
        Logs.Info(_dit.IsResident
            ? "[Duo] DiT kept resident from an earlier run."
            : $"[Duo] DiT {_ditResidentBytes / 1e9:F2} GB with reserve + run peak {plan.PeakBytes(decision.Placement) / 1e9:F2} GB vs "
                + $"{ditFree / 1e9:F2} GB free: " + (decision.DitResident ? "resident" : "streaming"));
        return decision;
    }

    /// <summary>Called when a block or a decode runs out of device memory: a run that holds the video decoder resident releases it and places it
    /// per call from then on, as a run whose plan chose per call would, and the call is retried. False when nothing was held beyond that route
    /// (also before the first video decode placed it, when the decision stands).</summary>
    private bool ReleaseResidentDecoder(DecoderRun run)
    {
        if (run.Placement != DuoDecoderPlacement.Resident || !_videoCodec.IsResident)
        {
            return false;
        }
        run.Placement = DuoDecoderPlacement.PerCall;
        _backend.Sync();
        _videoCodec.Release(force: true);
        _backend.TrimMemoryPool();
        Logs.Warning("[Duo] Out of device memory with the video decoder resident: it is released and placed per call for the rest of this run.");
        return true;
    }

    /// <summary>One run's decoder placement: the plan's decision, which an out-of-memory fallback lowers to per call, and the decoders whose
    /// placement failed.</summary>
    private sealed class DecoderRun(DuoDecoderPlacement placement)
    {
        public DuoDecoderPlacement Placement { get; set; } = placement;

        public HashSet<DuoCodecKind> Unplaceable { get; } = [];
    }

    /// <summary>Releases a preloaded model as the VRAM profile says (<paramref name="force"/> frees it anyway). One that was not preloaded can still
    /// have weights on the device, because CUDA makes a weight resident the second time an op uploads it; those are freed here, or they would stay
    /// while the pipeline is cached.</summary>
    private void EndRun(ResidentWeights model, Func<IEnumerable<Tensor>> weights, bool force = false)
    {
        if (model.IsResident)
        {
            model.Release(force);
        }
        else
        {
            // A run that threw or was cancelled can leave work queued that still reads them.
            _backend.Sync();
            _backend.FreeWeights(weights());
        }
    }

    /// <summary>The first sample of <paramref name="block"/> on the absolute clock, <c>ceil(block · 17 · 32000 / 24)</c>.</summary>
    internal static long FirstSample(int block)
    {
        long numerator = (long)block * DuoCodecSpec.Get("duo_5_17").Frames * DuoCodecSpec.SampleRate;
        return (numerator + DuoCodecSpec.Fps - 1) / DuoCodecSpec.Fps;
    }

    /// <summary>Joins the decoded blocks, each <c>[channel][sample]</c>, keeping each block's own span of the clock from its front, as
    /// upstream does: a block decodes to 29 latent steps (23200 samples) but lasts 22666 or 22667.</summary>
    internal static AudioBuffer Soundtrack(IReadOnlyList<float[]> blocks)
    {
        int total = checked((int)FirstSample(blocks.Count));
        float[][] channels = [new float[total], new float[total]];
        for (int block = 0; block < blocks.Count; block++)
        {
            int start = (int)FirstSample(block), keep = (int)FirstSample(block + 1) - start;
            int decoded = blocks[block].Length / 2;
            if (decoded < keep)
            {
                throw new InvalidOperationException($"Audio block {block} decoded {decoded} samples per channel; its span needs {keep}.");
            }
            blocks[block].AsSpan(0, keep).CopyTo(channels[0].AsSpan(start));
            blocks[block].AsSpan(decoded, keep).CopyTo(channels[1].AsSpan(start));
        }
        return new AudioBuffer { Channels = channels, SampleRate = DuoCodecSpec.SampleRate };
    }

    private static VideoGenerationResult Result(DuoOutput output, VideoRequest request, VideoEffectiveSettings settings)
    {
        int frameBytes = checked(settings.Width * settings.Height * 3);
        List<byte[]> frames = new(settings.Frames);
        foreach (DuoDecodedBlock block in output.Video)
        {
            if (block.Width != settings.Width || block.Height != settings.Height)
            {
                throw new InvalidOperationException(
                    $"The codec returned {block.Width}x{block.Height} frames for a {settings.Width}x{settings.Height} request.");
            }
            for (int frame = 0; frame < block.Frames; frame++)
            {
                frames.Add(block.Rgb.AsSpan(frame * frameBytes, frameBytes).ToArray());
            }
        }
        return VideoRecipeUtils.ToResult([.. frames], settings.Width, settings.Height, request, Soundtrack(output.Audio),
            DuoCodecSpec.Fps);
    }

    /// <summary>Whether the DiT can stay resident beside this run's memory peak (<see cref="DuoMemoryPlan.PeakBytes"/>). A backend that reports
    /// no free figure is taken to fit.</summary>
    private bool DitFits(long peakBytes)
    {
        (long freeBytes, _) = _backend.GetVramInfo();
        bool fits = DitFits(freeBytes, peakBytes);
        Logs.Info($"[Duo] DiT {_ditResidentBytes / 1e9:F2} GB with reserve + run peak {peakBytes / 1e9:F2} GB vs "
            + $"{freeBytes / 1e9:F2} GB free: " + (fits ? "resident" : "streaming"));
        return fits;
    }

    /// <summary>Whether the DiT fits <paramref name="freeBytes"/> beside <paramref name="peakBytes"/>; no figure is taken to fit.</summary>
    private bool DitFits(long freeBytes, long peakBytes) => freeBytes <= 0 || freeBytes >= _ditResidentBytes + peakBytes;

    /// <summary>Preloads <paramref name="weights"/>; false when they did not fit.</summary>
    private static bool TryPreload(ResidentWeights weights, string label)
    {
        try
        {
            weights.Preload();
            return true;
        }
        catch (OutOfVramException ex)
        {
            // Residency is an optimization: without it each operation uploads its own weights.
            Logs.Warning($"[Duo] {label} preload did not fit ({ex.Message}); streaming per call.");
            return false;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        // A kept model's device copies are freed by name, while its tensors still exist: the engine sweeps the device only when it
        // keeps no other pipeline.
        try
        {
            _dit.Release(force: true);
            _videoCodec.Release(force: true);
            _audioCodec.Release(force: true);
        }
        finally
        {
            // A backend being torn down refuses the free; the host memory is released either way.
            _transformer.Dispose();
            for (int i = _owned.Count - 1; i >= 0; i--)
            {
                _owned[i].Dispose();
            }
        }
    }

    private sealed class DecodeEnd(DuoRecipePipeline owner, DuoCodecKind kind, DecoderRun run) : IDisposable
    {
        public void Dispose() => owner.EndDecode(kind, run);
    }
}
