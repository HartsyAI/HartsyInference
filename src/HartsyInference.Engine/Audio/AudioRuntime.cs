using System.Runtime.CompilerServices;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>Device management for audio inference on ONE engine's backend: one generation at a time on that engine, other models evicted when a switch would not fit, one retry after evicting them when a run still runs out of VRAM, and activations plus the memory pool trimmed after every run. One instance per <see cref="InferenceEngine"/> — the caches and the generation lock used to be process-wide statics, which serialized audio across every GPU and handed engine B a runner whose weights lived on engine A's device.</summary>
internal sealed partial class AudioRuntime
{
    /// <summary>A switch asks for the incoming weights plus this fraction of them again (a fifth: 1.2×) for activations.</summary>
    private const long ActivationShareDivisor = 5;

    /// <summary>Serializes inference across this engine's requests — one device per engine.</summary>
    private readonly SemaphoreSlim _genLock = new(1, 1);

    /// <summary>Live host room on Windows and Linux. A missing reading does not imply zero free bytes.</summary>
    internal Func<long?> HostRoomProbe { get; set; } = HostMemoryInfo.LoadRoomBytes;

    /// <summary>One host and commit snapshot for a profiled load, shared with the engine preview.</summary>
    internal Func<HostMemoryReading>? AdmissionProbe { get; init; }

    /// <summary>An audio sweep may not free allocations held by the engine's other pipelines.</summary>
    internal Func<bool> OtherPipelinesResident { get; init; } = static () => false;

    /// <summary>Any cached runner may still own promoted weights on this engine's primary or stage devices.</summary>
    internal bool HasResidentRunners => _caches.Any(static cache => !cache.IsEmpty);

    private bool CanSweepDevice => !OtherPipelinesResident() && !HasResidentRunners;

    private readonly MemoryPolicy? _memory;
    private readonly IAudioRunnerCache[] _caches;

    /// <summary>Model that ran most recently — switches trigger the memory-pressure eviction check.</summary>
    private string? _lastKey;

    /// <summary>VRAM each model's latest load left in use, by <see cref="AudioJob.ModelKey"/>. Only touched under <see cref="_genLock"/>.</summary>
    private readonly Dictionary<string, long> _learnedBytes = new(StringComparer.Ordinal);

    /// <summary>The current runner's weight forecast survives an interrupted first call. Only a measurement
    /// of this residency can be credited against a later upload. Guarded by <see cref="_genLock"/>.</summary>
    private readonly Dictionary<string, (long ForecastBytes, long? HeldBytes)> _residentWeights = new(StringComparer.Ordinal);

    // A file can be replaced while an older runner remains loaded. Keep the inventory that was actually admitted.
    private readonly Dictionary<string, AudioLoadProfile> _residentProfiles = new(StringComparer.Ordinal);

    /// <summary>Open runner leases; <see cref="UnloadAll"/> revokes them before it drops their runners.</summary>
    private readonly List<AudioRunnerLease> _leases = [];
    private readonly object _leaseLock = new();
    private readonly Dictionary<AudioRunnerLease, Action> _deferredRelease = [];

    /// <summary>Bumped by every <see cref="UnloadAll"/>, so a lease whose open straddled a release is refused instead of
    /// holding a dropped runner or a disposed backend.</summary>
    private int _releaseEpoch;

    /// <summary>Free-host-RAM floor (KiB) below which switching models evicts every OTHER resident audio pipeline first. Runners otherwise accumulate (each holds multi-GB weight copies) until the kernel OOM-kills the process — observed at 21.8 GB RSS on a 32 GB box, and again at 11.5 GB with a desktop session sharing the machine, so the floor is generous. Override via vram.audioEvictBelowGb. Host RAM is process-wide, so with several engines each judges the floor independently — acceptable: the floor is generous and the VRAM check below is genuinely per-device.</summary>
    private static long EvictBelowAvailableKb =>
        EngineKnobs.AudioEvictBelowGb.Value * 1024 * 1024;

    /// <summary>Least free VRAM a switch accepts without evicting, whatever the incoming model is estimated to need.
    /// Override via vram.audioEvictFreeVramFloorMb.</summary>
    private static long FreeVramFloorBytes => EngineKnobs.AudioEvictFreeVramFloorMb.Value << 20;

    /// <summary>Resident speech pipelines, keyed by resolved repo.</summary>
    internal AudioRunnerCache<ITtsRunner> Tts { get; }

    /// <summary>Resident transcription pipelines, keyed by resolved repo.</summary>
    internal AudioRunnerCache<ISttRunner> Stt { get; }

    /// <summary>Resident music pipelines, keyed by resolved model key.</summary>
    internal AudioRunnerCache<IMusicRunner> Music { get; }

    /// <summary>Resident voice-conversion pipelines, keyed by resolved model key.</summary>
    internal AudioRunnerCache<IVcRunner> Vc { get; }

    /// <summary>Resident Demucs stem-separation pipelines, keyed by model name.</summary>
    internal AudioRunnerCache<DemucsRunner> Demucs { get; }

    /// <summary>Resident local DeFormer checkpoints, keyed by variant and path.</summary>
    internal AudioRunnerCache<DeFormerPipeline> DeFormer { get; }

    /// <summary>Resident MDX-Net vocal separators (Kim_Vocal_2), keyed by weights path or model id.</summary>
    internal AudioRunnerCache<MdxVocalRunner> Mdx { get; }

    /// <summary>Resident Inworld Voice Isolators, keyed by weights path or model id.</summary>
    internal AudioRunnerCache<VoiceIsolatorRunner> Isolator { get; }

    /// <summary>Resident live music models, keyed by model folder.</summary>
    internal AudioRunnerCache<ILiveMusicRunner> LiveMusic { get; }

    /// <summary>Resident Resemble-Enhance pipelines.</summary>
    internal AudioRunnerCache<EnhanceRunner> Enhance { get; }

    internal AudioRuntime(MemoryPolicy? memory = null)
    {
        _memory = memory;
        Tts = new AudioRunnerCache<ITtsRunner>("tts");
        Stt = new AudioRunnerCache<ISttRunner>("stt");
        Music = new AudioRunnerCache<IMusicRunner>("music");
        Vc = new AudioRunnerCache<IVcRunner>("vc");
        Demucs = new AudioRunnerCache<DemucsRunner>("fx:demucs");
        DeFormer = new AudioRunnerCache<DeFormerPipeline>("fx:deformer");
        Enhance = new AudioRunnerCache<EnhanceRunner>("fx:enhance");
        Mdx = new AudioRunnerCache<MdxVocalRunner>("fx:mdx");
        Isolator = new AudioRunnerCache<VoiceIsolatorRunner>("fx:isolator");
        LiveMusic = new AudioRunnerCache<ILiveMusicRunner>("livemusic");
        _caches = [Tts, Stt, Music, Vc, Demucs, DeFormer, Enhance, Mdx, Isolator, LiveMusic];
    }

    /// <summary>Revokes leases and drops this engine's audio pipelines only after generations and lease calls have stopped.</summary>
    internal void UnloadAll(int waitSeconds = 0)
    {
        TimeSpan budget = TimeSpan.FromSeconds(Math.Max(0, waitSeconds));
        long deadline = Environment.TickCount64 + (long)budget.TotalMilliseconds;
        bool held = _genLock.Wait(budget);
        if (!held)
        {
            // A generation still holds its pipeline. Dropping it now disposes the weights under that generation, which
            // fails it with ObjectDisposedException. Keep the resident models and report, so nothing is torn down under
            // a running job. The stack names the caller that asked for the release.
            Logs.Warning($"[Audio] Release skipped: a generation is still in flight after {waitSeconds}s; resident audio models are kept. Requested from:{Environment.NewLine}{Environment.StackTrace}");
            return;
        }
        try
        {
            bool drained = RevokeLeases(deadline);
            UnloadAllCore(drained);
        }
        finally
        {
            _genLock.Release();
        }
    }

    /// <summary>Runs one audio job under this engine's generation lock: evicts other models first when the switch would not fit, retries once after evicting every other unpinned model when the work still runs out of VRAM (unless that failure says a repeat cannot help and there was nothing to evict), then frees leftover activations and trims the pool so a finished generation leaves nothing behind. <paramref name="job"/> names the cache and bare key the work is about to load through <c>GetOrLoadAsync</c>, so the eviction sweep can keep exactly that runner.</summary>
    /// <remarks><paramref name="work"/> can therefore run twice, so it must release whatever it acquires itself. Set
    /// <paramref name="callerFallsBackFromOutOfVram"/> when the caller runs the work elsewhere if it still ends out of VRAM: that
    /// failure is then logged as a warning. Any other failure is logged as an error.</remarks>
    internal Task<T> RunAsync<T>(IBackend backend, AudioJob job, Func<CancellationToken, Task<T>> work, CancellationToken cancel,
        IReadOnlyList<IBackend>? stageBackends = null, bool callerFallsBackFromOutOfVram = false)
    {
        ArgumentNullException.ThrowIfNull(work);
        return RunWithLoadAsync(backend, job, (ct, _) => work(ct), cancel, stageBackends, callerFallsBackFromOutOfVram);
    }

    /// <summary>Runs a batch job that can identify the point at which its private weight conversions
    /// are visible in live readings. The second argument to work retires only those cold claims.
    /// Check a resident runner's workspace before a refusal can trigger eviction or post-run unload.</summary>
    internal async Task<T> RunWithLoadAsync<T>(IBackend backend, AudioJob job, Func<CancellationToken, Action, Task<T>> work,
        CancellationToken cancel, IReadOnlyList<IBackend>? stageBackends = null, bool callerFallsBackFromOutOfVram = false,
        Func<CancellationToken, MemoryReservation?>? reserveResident = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(work);
        job = ResolveJob(job);
        await _genLock.WaitAsync(cancel).ConfigureAwait(false);
        // Device gate INSIDE the engine's audio lock (gate is always innermost, process-wide lock order).
        // A layer-split job passes its stage backends so EVERY stage device is gated, not just the primary.
        using IDisposable turn = await AcquireTurnAsync(backend, stageBackends, cancel).ConfigureAwait(false);
        using AudioHostWindow? window = job.HostWindow;
        using WhisperDeviceWindow? decode = job.DecodeWindow;
        using MemoryReservation? workspace = reserveResident is not null && job.Cache.IsResident(job.Key) ? reserveResident(cancel) : null;
        using MemoryReservation? reservation = PrepareLoad(backend, job, stageBackends, cancel, out long conversions);
        LoadProbe probe = default;
        bool succeeded = false;
        try
        {
            Action weightsLoaded = window is null ? OnWeightsLoaded(reservation, conversions) : window.Loaded;
            probe = LoadProbe.Begin(backend, job, MeasureWarm(backend, job));
            T result;
            try
            {
                result = await work(cancel, weightsLoaded).ConfigureAwait(false);
            }
            catch (Exception ex) when (job.Memory?.AllowFallback != false && IsUncancelledOutOfVram(ex, cancel))
            {
                if (!EvictForRetry(backend, job, ex))
                {
                    throw;
                }
                probe = probe.Restart(backend);
                result = await work(cancel, weightsLoaded).ConfigureAwait(false);
            }
            succeeded = true;
            return result;
        }
        catch (OperationCanceledException)
        {
            Logs.Debug($"[Audio] '{job.ModelKey}' was cancelled.");
            throw;
        }
        catch (Exception ex) when (callerFallsBackFromOutOfVram && IsUncancelledOutOfVram(ex, cancel))
        {
            Logs.Warning($"[Audio] '{job.ModelKey}' failed out of VRAM, and its caller falls back: {OutOfVramException.FindIn(ex)?.Message}");
            Logs.Debug($"[Audio] '{job.ModelKey}' out-of-VRAM failure: {ex}");
            throw;
        }
        catch (Exception ex)
        {
            Logs.Error($"[Audio] '{job.ModelKey}' failed: {ex.Message}", ex);
            throw;
        }
        finally
        {
            FinishRun(backend, job, probe, succeeded);
        }
    }

    /// <summary>Streaming counterpart to <see cref="RunAsync{T}"/>: holds this engine's generation lock and device gate for the ENTIRE consumption of the returned stream, not just until <paramref name="work"/> returns — the underlying generation loop keeps running on the device until every item has been yielded. Releases when the consumer finishes draining, breaks early, or cancels; the async-iterator's <c>finally</c> below runs exactly once either way. Retries after running out of VRAM only while nothing has been yielded: a caller already holding the opening of the stream would get it twice. (C# forbids <c>yield return</c> inside a <c>try</c> with a <c>catch</c> clause, so unlike <see cref="RunAsync{T}"/> this does not itself log-and-rethrow — exceptions still propagate to the caller, they just aren't logged at this layer.)</summary>
    internal IAsyncEnumerable<T> RunStreamAsync<T>(IBackend backend, AudioJob job,
        Func<CancellationToken, IAsyncEnumerable<T>> work, CancellationToken cancel, IReadOnlyList<IBackend>? stageBackends = null)
    {
        ArgumentNullException.ThrowIfNull(work);
        return RunStreamWithLoadAsync(backend, job, (ct, _) => work(ct), cancel, stageBackends);
    }

    private static Action OnWeightsLoaded(MemoryReservation? reservation, long conversions)
    {
        void WeightsLoaded()
        {
            // A retry reuses the same runner. A second notification must not retire the decode cache.
            if (conversions == 0 || reservation is null) return;
            reservation.Materialized("host", conversions);
            reservation.Materialized("commit", conversions);
            conversions = 0;
        }
        return WeightsLoaded;
    }

    /// <summary>Retire the private load reservation once the streaming runner owns its weights.</summary>
    internal async IAsyncEnumerable<T> RunStreamWithLoadAsync<T>(IBackend backend, AudioJob job,
        Func<CancellationToken, Action, IAsyncEnumerable<T>> work, [EnumeratorCancellation] CancellationToken cancel,
        IReadOnlyList<IBackend>? stageBackends = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(work);
        job = ResolveJob(job);
        await _genLock.WaitAsync(cancel).ConfigureAwait(false);
        using IDisposable turn = await AcquireTurnAsync(backend, stageBackends, cancel).ConfigureAwait(false);
        IAsyncEnumerator<T>? items = null;
        using AudioHostWindow? window = job.HostWindow;
        using MemoryReservation? reservation = PrepareLoad(backend, job, stageBackends, cancel, out long conversions);
        LoadProbe probe = default;
        bool completed = false;
        try
        {
            Action weightsLoaded = window is null ? OnWeightsLoaded(reservation, conversions) : window.Loaded;
            probe = LoadProbe.Begin(backend, job, MeasureWarm(backend, job));
            items = work(cancel, weightsLoaded).GetAsyncEnumerator(cancel);
            bool yielded = false;
            bool retried = false;
            while (true)
            {
                bool more;
                try
                {
                    more = await items.MoveNextAsync().ConfigureAwait(false);
                }
                catch (Exception ex) when (!yielded && !retried && job.Memory?.AllowFallback != false && IsUncancelledOutOfVram(ex, cancel))
                {
                    retried = true;
                    IAsyncEnumerator<T> failed = items;
                    items = null;
                    await DisposeFailedAttemptAsync(failed, job).ConfigureAwait(false);
                    if (!EvictForRetry(backend, job, ex))
                    {
                        throw;
                    }
                    probe = probe.Restart(backend);
                    items = work(cancel, weightsLoaded).GetAsyncEnumerator(cancel);
                    continue;
                }
                if (!more)
                {
                    break;
                }
                yielded = true;
                yield return items.Current;
            }
            completed = true;
        }
        finally
        {
            try
            {
                if (items is not null)
                {
                    await items.DisposeAsync().ConfigureAwait(false);
                }
            }
            finally
            {
                FinishRun(backend, job, probe, completed);
            }
        }
    }

    /// <summary>Opens a lease on the runner for <paramref name="key"/>: loads or reuses it through <see cref="RunAsync{T}"/>, the same locked, gated and eviction-checked path a service call takes, then builds the lease, which pins the key, and registers it for revocation. Pinning inside the generation lock means no sweep can run between the load and the pin.</summary>
    /// <param name="estimateWeightBytes">Sizes the runner's weights for the switch check; see <see cref="AudioJob.EstimateWeightBytes"/>.</param>
    internal Task<TLease> OpenLeaseAsync<TRunner, TLease>(IBackend backend, AudioRunnerCache<TRunner> cache, string key,
        Func<CancellationToken, Task<TRunner>> load, Func<TRunner, TLease> create, CancellationToken cancel,
        IReadOnlyList<IBackend>? stageBackends = null, Func<long>? estimateWeightBytes = null,
        MemoryPolicy? memory = null, Func<AudioLoadProfile?>? readProfile = null, AudioHostWindow? hostWindow = null,
        LiveMusicDeviceWindow? sessionDevice = null)
        where TRunner : class, IDisposable
        where TLease : AudioRunnerLease
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(load);
        ArgumentNullException.ThrowIfNull(create);
        cancel.ThrowIfCancellationRequested();
        // Calls through a long-lived lease run outside RunAsync. They cannot recheck live budgets or
        // synchronously evict on final unpin while the caller may already own a device gate.
        AudioJob job = new(cache, key, estimateWeightBytes)
        {
            Memory = memory, ReadProfile = readProfile, HostWindow = hostWindow, SessionDevice = sessionDevice,
        };
        MemoryPolicy? effective = ResolveJob(job).Memory;
        if (effective?.Retention == "unload")
            throw new NotSupportedException("A pinned audio lease cannot unload after each call. Use a single audio request or automatic retention.");
        if (backend.Device.IsGpu && effective?.ConstrainsVram == true)
            throw new NotSupportedException("A pinned audio lease cannot enforce device budgets on subsequent calls. Use a single audio request.");
        int epoch = Volatile.Read(ref _releaseEpoch);
        return RunWithLoadAsync(backend, job, async (ct, loaded) =>
        {
            ct.ThrowIfCancellationRequested();
            TRunner runner = await cache.GetOrLoadAsync(key, load, ct).ConfigureAwait(false);
            loaded();
            sessionDevice?.BeforeOpen();
            ct.ThrowIfCancellationRequested();
            TLease lease = create(runner);
            Register(lease, epoch, ct);
            return lease;
        }, cancel, stageBackends);
    }

    /// <summary>Forgets a disposed lease and releases any retired runner after its last call.</summary>
    internal void Unregister(AudioRunnerLease lease)
    {
        Action? release;
        lock (_leaseLock)
        {
            _leases.Remove(lease);
            _deferredRelease.Remove(lease, out release);
        }
        release?.Invoke();
    }

    /// <summary>The free VRAM a switch needs to skip eviction: the floor, or the incoming weights plus room beside them
    /// — a fifth more, and never less than auto-promotion's headroom, because a weight that would leave less than that
    /// free is not made resident at all and streams over PCIe on every use instead of failing.</summary>
    internal static long SwitchThresholdBytes(long needBytes)
    {
        long floor = FreeVramFloorBytes;
        if (needBytes <= 0)
        {
            return floor;
        }
        long beside = Math.Max(needBytes / ActivationShareDivisor, EngineKnobs.AutopromoteHeadroomMb.Value << 20);
        return Math.Max(floor, needBytes + beside);
    }

    private void UnloadAllCore(bool drained)
    {
        foreach (IAudioRunnerCache cache in _caches)
        {
            if (drained)
            {
                cache.UnloadAllExcept(null, includePinned: true);
            }
            else
            {
                cache.DetachAll(Retire);
            }
        }
        lock (_leaseLock)
        {
            _leases.Clear();
        }
        _residentWeights.Clear();
        _residentProfiles.Clear();
        _retained.Clear();
        _lastKey = null;
    }

    private void Retire(string modelKey, Action dispose)
    {
        int remaining = 0;
        lock (_leaseLock)
        {
            foreach (AudioRunnerLease lease in _leases)
            {
                if (lease.ModelKey == modelKey)
                {
                    remaining++;
                    _deferredRelease.Add(lease, Release);
                }
            }
            if (remaining > 0)
            {
                return;
            }
        }
        dispose();

        void Release()
        {
            if (Interlocked.Decrement(ref remaining) == 0)
            {
                dispose();
            }
        }
    }

    /// <summary>Closes every open lease, each waiting what is left of the release budget for its call in flight.</summary>
    private bool RevokeLeases(long deadline)
    {
        AudioRunnerLease[] open;
        lock (_leaseLock)
        {
            _releaseEpoch++;
            open = [.. _leases];
        }
        // Timed-out leases remain registered until their runner is detached under the generation lock.
        bool drained = true;
        foreach (AudioRunnerLease lease in open)
        {
            TimeSpan wait = TimeSpan.FromMilliseconds(Math.Max(0, deadline - Environment.TickCount64));
            if (!lease.Revoke(wait))
            {
                drained = false;
                Logs.Warning($"[Audio] Deferring disposal of '{lease.ModelKey}' until the active lease call exits.");
            }
        }
        return drained;
    }

    /// <summary>Publish a new lease only if neither cancellation nor a release overtook its construction.</summary>
    private void Register(AudioRunnerLease lease, int epoch, CancellationToken cancel)
    {
        try
        {
            lock (_leaseLock)
            {
                cancel.ThrowIfCancellationRequested();
                if (_releaseEpoch != epoch)
                    throw new ObjectDisposedException(lease.GetType().Name,
                        $"The engine released its audio models while the lease on '{lease.ModelKey}' was opening.");
                _leases.Add(lease);
            }
        }
        catch
        {
            // Closing unregisters under the same lock and may call into the model.
            try { lease.Dispose(); }
            catch (Exception error) { Logs.Warning($"[Audio] Rejected lease cleanup failed ({error.GetType().Name})."); }
            throw;
        }
    }

    private async ValueTask<IDisposable> AcquireTurnAsync(IBackend backend, IReadOnlyList<IBackend>? stages, CancellationToken cancel)
    {
        try
        {
            IDisposable gate = stages is { Count: > 0 }
                ? await DeviceGate.AcquireAllAsync([backend, .. stages], cancel).ConfigureAwait(false)
                : await DeviceGate.AcquireAsync(backend, cancel).ConfigureAwait(false);
            return new AudioTurn(gate, _genLock);
        }
        catch
        {
            // The audio lock is held even when cancellation prevents the device gate from being acquired.
            _genLock.Release();
            throw;
        }
    }

    private sealed class AudioTurn(IDisposable gate, SemaphoreSlim generation) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            try
            {
                gate.Dispose();
            }
            finally
            {
                generation.Release();
            }
        }
    }

    /// <summary>Check constraints that can be refused before a request opens even its first stage.</summary>
    internal static void ValidateConstraints(MemoryPolicy memory)
    {
        if (!memory.AllowsStorage)
            throw new NotSupportedException("Audio runners cannot guarantee that all file-backed weights remain in RAM.");
        if (memory.RamLimitBytes is not null || memory.RamReserveBytes > 0 || memory.PinnedRamLimitBytes is not null)
            throw new NotSupportedException("Audio runners do not yet expose a bounded host or pinned memory profile.");
        if (memory.Mode == "offload" || memory.SplitMode is "expert" or "tensor" or "component" || memory.SplitRatios is not null)
            throw new NotSupportedException("This audio runner does not implement the requested device placement.");
    }

    /// <summary>Check declared stages before opening them and physical stages again at admission.</summary>
    internal static void ValidateDevicePolicy(MemoryPolicy memory, bool gpu, bool multipleGpuStages)
    {
        if ((gpu || multipleGpuStages) && (!memory.AllowsCpuOffload || memory.Mode == "gpu"))
            throw new NotSupportedException("Audio runners cannot guarantee fully resident GPU weights.");
        if ((memory.Mode == "split" || memory.SplitMode == "layer") && (!gpu || !multipleGpuStages))
            throw new NotSupportedException("The requested audio split requires at least two distinct GPU stages.");
    }

    /// <summary>Checks runner capabilities before admission or a preview. No device buffers are opened here.</summary>
    internal static void ValidatePolicy(IBackend backend, MemoryPolicy? memory, IReadOnlyList<IBackend>? stages)
    {
        if (memory is not null)
        {
            MemoryDevices.RequireAllowed(backend.Device.ToString(), memory);
            ValidateConstraints(memory);
            ValidateDevicePolicy(memory, backend.Device.IsGpu, stages?.Any(stage => stage.Device.IsGpu && stage.DeviceKey != backend.DeviceKey) == true);
            if (stages is { Count: > 0 } && memory.ConstrainsVram)
                throw new NotSupportedException("This audio runner does not expose per-stage device memory forecasts.");
            if (stages is { Count: > 0 })
            {
                foreach (IBackend stage in stages)
                {
                    MemoryDevices.RequireAllowed(stage.Device.ToString(), memory);
                    if ((!memory.AllowsMultiGpu || memory.Mode == "gpu") && stage.DeviceKey != backend.DeviceKey)
                        throw new ArgumentException("The audio placement uses multiple GPUs, which the engine policy disables.");
                }
            }
        }
    }

    /// <summary>Returns a stable weight forecast without waiting for a running request or probing devices.
    /// Null means busy. An unmeasured resident must budget the full forecast for another upload.</summary>
    internal (bool Cached, long ForecastBytes, long? HeldBytes)? PreviewWeights(AudioJob job) => PreviewWeights(job, out _);

    /// <summary>Inspect the cached runner identity without waiting for generation or opening a backend.</summary>
    internal (bool Cached, MusicHostProfile? Profile)? PreviewMusic(string key)
    {
        if (!_genLock.Wait(0)) return null;
        try
        {
            IMusicRunner? runner = Music.Resident(key);
            return (runner is not null, (runner as MusicRunner)?.HostProfile);
        }
        finally
        {
            _genLock.Release();
        }
    }

    internal (bool Cached, long ForecastBytes, long? HeldBytes)? PreviewWeights(AudioJob job, out AudioLoadProfile? profile) =>
        PreviewWeights(job, out profile, out _);

    internal (bool Cached, long ForecastBytes, long? HeldBytes)? PreviewWeights(AudioJob job, out AudioLoadProfile? profile,
        out long reclaimable)
    {
        profile = null;
        reclaimable = 0;
        if (!_genLock.Wait(0)) return null;
        try
        {
            profile = ProfileFor(job);
            if (job.HostWindow is { } window)
            {
                profile = window.Project(profile);
                if (profile is not null) reclaimable = IdleHostWeights(job).Sum(static item => item.Bytes);
            }
            // A local preview must never ask the cache to create a missing repository or refresh stand-ins.
            if (profile is null && job.ReadProfile is not null) return (job.Cache.IsResident(job.Key), 0, null);
            return WeightsFor(job, profile);
        }
        finally
        {
            _genLock.Release();
        }
    }

    private AudioLoadProfile? ProfileFor(AudioJob job) =>
        job.Cache.IsResident(job.Key) ? _residentProfiles.GetValueOrDefault(job.ModelKey) : job.ReadProfile?.Invoke();

    private (bool Cached, long ForecastBytes, long? HeldBytes) WeightsFor(AudioJob job, AudioLoadProfile? profile)
    {
        if (!job.Cache.IsResident(job.Key)) return (false, profile?.DevicePeakBytes ?? EstimateNeedBytes(job), null);
        (long forecast, long? held) = _residentWeights.GetValueOrDefault(job.ModelKey);
        // A decode cache is disposed after each window and cannot be credited as resident.
        if (profile is not null && held.HasValue) held = Math.Min(held.Value, profile.DeviceWeightBytes);
        return (true, forecast, held);
    }

    /// <summary>The peak compared with the per-model cap includes held weights. Live free bytes
    /// already exclude those copies, so only remaining uploads and the reserve need a claim.</summary>
    internal static (long PeakBytes, long RequiredBytes) PlanDeviceWeights(long forecastBytes, long heldBytes, long reserveBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(forecastBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(heldBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(reserveBytes);
        long peak = Math.Max(forecastBytes, heldBytes);
        return (peak, checked(peak - heldBytes + reserveBytes));
    }

    private AudioJob ResolveJob(AudioJob job) =>
        job with { Memory = job.Memory is null ? _memory : MemoryPolicy.Resolve(_memory, job.Memory) };

    /// <summary>Speech leases and explicit voice pins hold the same runner as a speech request.
    /// Other audio services can pin a working set across multiple stages of their own run.</summary>
    internal string? SpeechUnloadConflict(AudioJob job) =>
        ReferenceEquals(job.Cache, Tts) && job.Memory?.Retention == "unload" && Tts.IsPinned(job.Key)
            ? "This speech runner is pinned. Release its lease or use automatic retention before requesting unload."
            : null;

    private static bool DeviceBudgeted(AudioJob job) => job.Memory?.ConstrainsVram == true;

    // A later transcription can set a device limit after an unrestricted call promoted or released weights.
    private bool MeasureWarm(IBackend backend, AudioJob job) =>
        DeviceBudgeted(job) || (ReferenceEquals(job.Cache, Stt) && backend.Device.IsGpu);

    private MemoryReservation? PrepareLoad(IBackend backend, AudioJob job, IReadOnlyList<IBackend>? stages, CancellationToken cancel,
        out long conversions)
    {
        cancel.ThrowIfCancellationRequested();
        ValidatePolicy(backend, job.Memory, stages);
        if (SpeechUnloadConflict(job) is string conflict) throw new NotSupportedException(conflict);
        AudioLoadProfile? profile = ProfileFor(job);
        bool resident = job.Cache.IsResident(job.Key);
        conversions = resident ? 0 : profile?.ColdPrivateBytes ?? 0;
        // A lease or an earlier uncapped load may have cached the runner before a local inventory
        // was available. Generic file sizes omit the per-window decode state.
        if (backend.Device.IsGpu && DeviceBudgeted(job) && job.ReadProfile is not null && profile is null)
            throw new NotSupportedException("No verified local Whisper inventory for this runner. Check the selected variant and its local model files."
                + (resident ? " Unload and reopen the model to refresh its inventory." : ""));
        // Admission precedes the work's try/finally for both batch and streaming. Publish only the
        // runner inventory, never the window's per-call projection, after all claims have succeeded.
        string key = job.ModelKey;
        MemoryReservation? reservation = null;
        try
        {
            reservation = ReserveLoad(backend, job, stages, profile, resident, cancel, out long? deviceForecast);
            if (!resident)
            {
                ForgetRunner(key);
                if (profile is not null) _residentProfiles[key] = profile;
                if (deviceForecast is long bytes) _residentWeights[key] = (bytes, null);
            }
            return reservation;
        }
        catch
        {
            reservation?.Dispose();
            if (!resident)
            {
                ForgetRunner(key);
                if (_lastKey == key) _lastKey = null;
            }
            throw;
        }
    }

    private void ForgetRunner(string key)
    {
        _residentWeights.Remove(key);
        _residentProfiles.Remove(key);
        _retained.Remove(key);
    }

    private MemoryReservation? ReserveLoad(IBackend backend, AudioJob job, IReadOnlyList<IBackend>? stages,
        AudioLoadProfile? profile, bool resident, CancellationToken cancel, out long? deviceForecast)
    {
        deviceForecast = null;
        MemoryReservation? Reserve(MemoryClaim? device = null)
        {
            List<MemoryClaim> claims = [];
            // A phase window already owns the host claim, including when a GPU runs the kernels.
            if (profile is not null && job.HostWindow is null)
            {
                AudioLoadProfile host = ReferenceEquals(job.Cache, Stt) ? profile.TranscriptionHost(backend.Device.IsCuda) : profile;
                if (AdmissionProbe is null)
                    host.AddHostClaims(claims, resident, HostRoomProbe(), HostMemoryInfo.AvailableCommitBytes());
                else
                {
                    HostMemoryReading machine = AdmissionProbe();
                    host.AddHostClaims(claims, resident, machine.LoadRoom(allowStorage: true), machine.AvailableCommitBytes);
                }
            }
            if (device.HasValue) claims.Add(device.Value);
            return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
        }
        if (job.HostWindow is { } window)
        {
            if (!backend.Device.IsCpu && !window.SupportsGpu)
                throw new InvalidOperationException("CPU audio phases require the CPU backend.");
            BeginHostWindow(window, job, profile, resident, cancel);
            if (backend.Device.IsCpu)
            {
                if (profile is null) EvictOthersUnderMemoryPressure(backend, job, 0);
                else _lastKey = job.ModelKey;
                return null;
            }
        }
        if (!backend.Device.IsGpu)
        {
            EvictOthersUnderMemoryPressure(backend, job, 0);
            return Reserve();
        }
        long reserve = job.Memory?.VramReserveBytes ?? 0;
        bool capped = DeviceBudgeted(job);
        (bool cached, long forecast, long? held) = WeightsFor(job, profile);
        (long peak, long required) = PlanDeviceWeights(forecast, held ?? 0, reserve);
        // A host-only inventory knows nothing about device promotion. Preserve the measured switch
        // heuristic for Auto, but never store a sample as the runner forecast used by a later hard cap.
        if (!cached && !capped && profile is { DevicePeakBytes: 0 })
            required = Math.Max(required, _learnedBytes.GetValueOrDefault(job.ModelKey));
        if (capped)
        {
            if (forecast == 0 || SafeVramInfo(backend).TotalBytes <= 0)
                throw new NotSupportedException("The requested audio device limit requires a runner weight forecast and free VRAM telemetry.");
            if (job.Memory?.VramLimitBytes is long cap && peak > cap)
                throw new OutOfVramException(MemoryReservation.LimitReason(backend.DeviceKey, peak, cap, loadOnly: true)) { RetryCannotHelp = true };
        }
        // A cached runner need not hold any device weights between calls (Dia, F5, ZipVoice, YuE).
        // Keep the original switch and streaming behavior for automatic, unrestricted execution.
        EvictOthersUnderMemoryPressure(backend, job, cached && !capped ? 0 : required - reserve);
        if (!cached) deviceForecast = forecast;
        if (job.SessionDevice is { } session && profile is not null)
            return session.Reserve(profile, cached, LiveMusicDeviceWindow.StreamingHeadroom(backend.Device.IsCuda, job.Memory!));
        if (stages is { Count: > 0 } || (cached && !capped && profile is null) || required == 0) return Reserve();
        (long free, long total) = SafeVramInfo(backend);
        if (total <= 0 && capped) throw new NotSupportedException("The audio device stopped reporting free VRAM.");
        if (total <= 0) return Reserve();
        long available = Math.Clamp(free, 0, total);
        if (!capped && required > available) return Reserve();
        MemoryReservation? claim = Reserve(new MemoryClaim(backend.DeviceKey, required, available));
        if (claim is not null)
            job.DecodeWindow?.Attach(claim, required - reserve, profile?.DecodeCacheBytes ?? 0, reserve, capped);
        return claim;
    }

    /// <summary>When switching to a different model, drops every other resident pipeline if free host RAM is under its floor or free VRAM is under <see cref="SwitchThresholdBytes"/> for the incoming model's estimated need, keeping the incoming runner (asked for by ITS cache's bare key) and every pinned runner. Same-model repeat requests never evict, so warm generation stays warm. The keep decision has to go through <see cref="AudioJob.Cache"/>: the caches store bare keys, and handing them the prefixed <see cref="AudioJob.ModelKey"/> used to match nothing, so under pressure every switch evicted the model about to run and reloaded it.</summary>
    private void EvictOthersUnderMemoryPressure(IBackend backend, AudioJob job, long needBytes)
    {
        string modelKey = job.ModelKey;
        if (string.Equals(_lastKey, modelKey, StringComparison.Ordinal))
        {
            return;
        }
        long availableKb = ReadAvailableMemoryKb();
        (long freeVramBytes, long totalVramBytes) = SafeVramInfo(backend);
        bool hostLow = availableKb >= 0 && availableKb < EvictBelowAvailableKb;
        // Gated on the TOTAL, not on free being non-zero: a backend that reports honestly can say zero free, and
        // testing free itself skipped eviction in precisely the case it was written for.
        bool vramLow = totalVramBytes > 0 && freeVramBytes < SwitchThresholdBytes(needBytes);
        if ((hostLow || vramLow) && job.Memory?.Retention != "keep")
        {
            IReadOnlyList<string> evicted = UnloadOthers(backend, job);
            string need = needBytes > 0 ? $"needs ~{ByteFormat.GbF1(needBytes)}, " : "";
            Logs.Info($"[Audio] Switching to '{modelKey}' ({need}{ByteFormat.GbF1(freeVramBytes)} VRAM free, "
                + $"{availableKb / 1024 / 1024.0:0.0} GB host RAM free) — unloaded {Describe(evicted)}.");
        }
        // Set before the work runs, so a repeat after a failed load skips this check; the OOM retry makes room.
        _lastKey = modelKey;
    }

    /// <summary>Device bytes the incoming model will add: none when it is already loaded, else the larger of what its
    /// latest load left in use and what its files on disk size to.</summary>
    /// <remarks>The larger rather than the learned figure alone: a runner that uploads its weights for one run and frees
    /// them at its end (Dia, F5, ZipVoice, YuE) leaves almost nothing in use, and a first run on a crowded card leaves
    /// only what it managed to promote — both teach a figure far below what the next load needs.</remarks>
    private long EstimateNeedBytes(AudioJob job)
    {
        if (job.Cache.IsResident(job.Key))
        {
            return 0;
        }
        _learnedBytes.TryGetValue(job.ModelKey, out long learned);
        // Sized afresh each time: it runs only for a model that is not loaded, and a file replaced since is then seen.
        long onDisk = job.EstimateWeightBytes is null ? 0 : Math.Max(0, job.EstimateWeightBytes());
        return Math.Max(learned, onDisk);
    }

    /// <summary>Drops idle runners except the incoming, retained and pinned ones, then forces their device memory back:
    /// disposal only drops host references, and the finalizers that free the promoted GPU copies otherwise drain lazily
    /// on the compute thread, leaving the card full for the model about to load. Returns the prefixed keys dropped.</summary>
    private List<string> UnloadOthers(IBackend backend, AudioJob job, bool retry = false)
    {
        List<string> evicted = [];
        foreach (IAudioRunnerCache cache in _caches)
        {
            foreach (string key in cache.ResidentKeys)
            {
                if (ReferenceEquals(cache, job.Cache) && key == job.Key) continue;
                string modelKey = new AudioJob(cache, key).ModelKey;
                if (_retained.Contains(modelKey) || !cache.UnloadIfUnpinned(key)) continue;
                ForgetRunner(modelKey);
                evicted.Add(modelKey);
            }
        }
        // The one place the collect is load-bearing: see the summary.
        if (retry || evicted.Count > 0) ReturnDeviceMemory(backend);
        return evicted;
    }

    /// <summary>Drops the runner under <paramref name="key"/> from <paramref name="cache"/> and gives its device memory back, for a job that must have its model
    /// gone before the next job loads another (the transcriber of a cover, which must not sit on the card beside the music model). Call it from inside the job's
    /// work, which holds the generation lock. A runner a caller pinned stays. Reports whether one was dropped.</summary>
    /// <remarks>Only the runner's own weights are freed. The sweep that frees every cached allocation runs only when nothing else is resident: it would take the weights
    /// of a music model that is still loaded, and the next run would upload them again.</remarks>
    /// <param name="weightsOf">The device weights of the runner, to free by name.</param>
    internal bool Release<TRunner>(AudioRunnerCache<TRunner> cache, string key, IBackend backend, Func<TRunner, IEnumerable<Tensor>> weightsOf)
        where TRunner : class, IDisposable
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weightsOf);
        if (!cache.Unload(key, runner => backend.FreeWeights([.. weightsOf(runner)])))
        {
            return false;
        }
        ForgetRunner(new AudioJob(cache, key).ModelKey);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        try
        {
            if (CanSweepDevice)
            {
                backend.FreeAllDeviceMemory();
            }
            else
            {
                backend.TrimMemoryPool();
            }
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio] Releasing device memory after '{cache.Category}:{key}' failed: {ex.Message}");
        }
        Logs.Debug($"[Audio] Released '{cache.Category}:{key}' and its device memory.");
        return true;
    }

    /// <summary>Collects what still holds device copies of the weights just dropped, then frees the device's pool.</summary>
    private void ReturnDeviceMemory(IBackend backend)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        try
        {
            if (CanSweepDevice) backend.FreeAllDeviceMemory();
            else backend.TrimMemoryPool();
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio] Releasing device memory on eviction failed: {ex.Message}");
        }
    }

    /// <summary>Whether <paramref name="error"/> is an out-of-VRAM failure that nobody cancelled: what earns the one retry, and what a
    /// caller with a fallback acts on.</summary>
    internal static bool IsUncancelledOutOfVram(Exception error, CancellationToken cancel) =>
        !cancel.IsCancellationRequested && OutOfVramException.FindIn(error) is not null;

    /// <summary>Clears the device for the retry after <paramref name="error"/>: every other evictable runner goes, whether
    /// or not this run was a switch. False when the retry is pointless: the stage that failed was already at its smallest
    /// memory plan (<see cref="OutOfVramException.RetryCannotHelp"/>) and no other runner was there to make room.</summary>
    private bool EvictForRetry(IBackend backend, AudioJob job, Exception error)
    {
        if (job.Memory?.Retention == "keep") return false;
        IReadOnlyList<string> evicted = UnloadOthers(backend, job, retry: true);
        if (evicted.Count == 0 && OutOfVramException.FindIn(error) is { RetryCannotHelp: true })
        {
            Logs.Warning($"[Audio] '{job.ModelKey}' ran out of VRAM at its smallest memory plan and no other model could be evicted; not retrying.");
            return false;
        }
        (long freeBytes, _) = SafeVramInfo(backend);
        Logs.Warning($"[Audio] '{job.ModelKey}' ran out of VRAM ({OutOfVramException.FindIn(error)?.Message}) — unloaded "
            + $"{Describe(evicted)} and released device memory ({ByteFormat.GbF1(freeBytes)} free); retrying once.");
        return true;
    }

    /// <summary>Disposes a stream attempt that failed, so its own cleanup runs before the retry starts the next one.</summary>
    private static async ValueTask DisposeFailedAttemptAsync<T>(IAsyncEnumerator<T> failed, AudioJob job)
    {
        try
        {
            await failed.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Audio] Disposing the failed attempt of '{job.ModelKey}' threw: {ex.Message}");
        }
    }

    /// <summary>Post-run device hygiene, then what the run taught. Drops leftover GPU activations and returns pool-reserved-but-free blocks to the driver; cached (promoted) weights stay resident, so warm latency is unaffected — without this, finished generations left multi-GB of dead activations and pool reservations on the card. What a successful load still holds after that is its runner's footprint.</summary>
    private void FinishRun(IBackend backend, AudioJob job, LoadProbe probe, bool succeeded)
    {
        bool cleaned = false;
        try
        {
            if (job.Memory?.Retention == "unload" && job.Cache.UnloadIfUnpinned(job.Key))
                _lastKey = null;
            backend.FreeActivations();
            backend.TrimMemoryPool();
            cleaned = true;
        }
        catch (Exception ex)
        {
            if (_residentWeights.TryGetValue(job.ModelKey, out (long ForecastBytes, long? HeldBytes) previous))
                _residentWeights[job.ModelKey] = (previous.ForecastBytes, null);
            Logs.Warning($"[Audio] Post-generation device cleanup failed: {ex.Message}");
        }
        if (!job.Cache.IsResident(job.Key))
        {
            ForgetRunner(job.ModelKey);
            return;
        }
        if (succeeded && job.Memory?.Retention == "keep") _retained.Add(job.ModelKey);
        if (!cleaned || !probe.Loads && !MeasureWarm(backend, job)) return;
        if (!_residentWeights.TryGetValue(job.ModelKey, out (long ForecastBytes, long? HeldBytes) resident)) return;
        // A failed load or a stopped stream can still leave a runner in the cache. Keep its own
        // forecast, never a previous runner's credit. A later call can pay for a complete upload.
        _residentWeights[job.ModelKey] = (resident.ForecastBytes, null);
        if (probe.TotalBytes <= 0) return;
        (long freeBytes, long totalBytes) = SafeVramInfo(backend);
        if (totalBytes == probe.TotalBytes)
        {
            // The reading is device-wide, so other users can move it too. Measure after cleanup even
            // when a stream was interrupted, but learn a future cold-load estimate only on success.
            long prior = probe.Loads ? 0 : resident.HeldBytes ?? 0;
            long held = Math.Clamp(prior + probe.FreeBytes - freeBytes, 0, totalBytes);
            _residentWeights[job.ModelKey] = (resident.ForecastBytes, held);
            if (succeeded && probe.Loads) _learnedBytes[job.ModelKey] = held;
            Logs.Debug($"[Audio] '{job.ModelKey}' holds {ByteFormat.GbF1(held)} of VRAM after cleanup.");
        }
    }

    /// <summary>The keys a sweep dropped, for its log line.</summary>
    private static string Describe(IReadOnlyList<string> evicted) =>
        evicted.Count == 0 ? "nothing (no other model could be evicted)" : string.Join(", ", evicted);

    /// <summary>Host room in KiB after competing loads, or -1 for unknown. Zero is a known, exhausted budget.</summary>
    private long ReadAvailableMemoryKb()
    {
        long? bytes = MemoryReservation.Available("host", HostRoomProbe());
        if (bytes is null) Logs.Debug("[Audio] Free host memory is unreadable; host-memory eviction disabled.");
        return bytes is { } b ? b / 1024 : -1;
    }

    /// <summary>Free and total device memory, or <c>(0, 0)</c> when this backend does not report it.</summary>
    /// <remarks>Both halves, because free alone cannot say whether zero means "nothing left" or "no report" — and
    /// on a backend that reports honestly, nothing left is exactly the state eviction exists for. A total above
    /// zero is what marks the number as real.</remarks>
    internal static (long FreeBytes, long TotalBytes) SafeVramInfo(IBackend backend)
    {
        try
        {
            (long free, long total) = backend.GetVramInfo();
            return (MemoryDeviceInventory.ConstrainFree(backend, free), total);
        }
        catch (Exception ex)
        {
            Logs.Debug($"[Audio] Backend VRAM query failed ({ex.Message}) — VRAM eviction disabled.");
            return (0, 0);
        }
    }

    /// <summary>Device memory before a job that loads its runner, so the run can say what the load left in use.</summary>
    /// <param name="Loads">The runner was not resident when the job started.</param>
    /// <param name="FreeBytes">Free VRAM just before the work, after any eviction.</param>
    /// <param name="TotalBytes">Total VRAM; zero when the backend does not report it.</param>
    private readonly record struct LoadProbe(bool Loads, long FreeBytes, long TotalBytes)
    {
        /// <summary>Under a device budget, warm runners can also promote or release weights during a call.</summary>
        public static LoadProbe Begin(IBackend backend, AudioJob job, bool remeasure)
        {
            bool loads = !job.Cache.IsResident(job.Key);
            if (!loads && !remeasure) return default;
            (long free, long total) = SafeVramInfo(backend);
            return new LoadProbe(loads, free, total);
        }

        /// <summary>The same probe measured again after a retry's sweep moved the baseline.</summary>
        public LoadProbe Restart(IBackend backend)
        {
            if (!Loads && TotalBytes <= 0) return this;
            (long free, long total) = SafeVramInfo(backend);
            return new LoadProbe(Loads, free, total);
        }
    }
}
