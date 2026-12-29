using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Runtime;
using HartsyInference.Cuda;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Typed decisions behind <c>/v1/systemone</c>. A checkpoint is a Hugging Face directory; one pipeline is cached per directory. Cloudflare Clef
/// is a sharded backbone with <c>joint_head.safetensors</c> and <c>tokenizer.json</c> (Qwen3.5), Clef-2 the same with a Qwen4 backbone (<c>model_type</c> <c>qwen4_moe</c>, <c>tiktoken.model</c>); NVIDIA Nemotron Decision is one <c>model.safetensors</c> whose
/// <c>config.json</c> names <c>NemotronForDecision</c>, with <c>decision.json</c>.</summary>
public sealed class DecisionService : IDecisionService, IDisposable
{
    private readonly InferenceEngine _engine;
    private sealed record CachedDecision(IDecisionPipeline Model, DecisionCheckpointFile[] Files);
    private readonly Dictionary<string, CachedDecision> _models = new(FileSystemPathIdentity.Comparer);

    internal DecisionService(InferenceEngine engine)
    {
        _engine = engine;
        Opener = OpenCheckpoint;
    }

    /// <summary>Opens the pipeline of a release directory; a test replaces it.</summary>
    internal Func<string, IBackend, IDecisionPipeline> Opener { get; set; }

    /// <inheritdoc/>
    public async Task<string> DecideAsync(ModelSpec spec, string requestJson, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentException.ThrowIfNullOrWhiteSpace(requestJson);
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass the release directory via the model spec.");
        }
        path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        await _engine.DecisionExecution.WaitAsync(cancel).ConfigureAwait(false);
        try
        {
            _engine.CheckDecisionAdmission();
            cancel.ThrowIfCancellationRequested();
            MemoryPolicy? policy = _engine.MemoryPolicy is null ? null : _engine.ResolvePrimaryMemory(null);
            IBackend backend = _engine.Backend;
            if (policy is not null)
            {
                MemoryDevices.ValidateBackend(backend, policy);
                ValidateMemory(policy, backend.Device, IsGguf(path));
            }
            using IDisposable device = await _engine.AcquireDecisionDevicesAsync(cancel).ConfigureAwait(false);
            _engine.CheckDecisionAdmission();
            cancel.ThrowIfCancellationRequested();
            string dir = ReleasePath(path, backend);
            if (policy?.Retention != "unload") return Open(dir, backend, cancel).Decide(backend, requestJson, cancel);

            // An unload request never publishes an entry that another caller could still be using.
            // A preload may outlive its tensors on a shared GPU backend. CUDA GGUF already owns a private backend.
            IDecisionPipeline transient = IsolateTransient(backend.Device, IsGguf(dir))
                ? OpenOnOwnBackend(backend.Device, own => Opener(dir, own))
                : Opener(dir, backend);
            bool completed = false;
            try
            {
                cancel.ThrowIfCancellationRequested();
                string result = transient.Decide(backend, requestJson, cancel);
                completed = true;
                return result;
            }
            finally
            {
                try { transient.Dispose(); }
                catch (Exception) when (!completed) { /* Preserve the decision failure or cancellation. */ }
            }
        }
        finally
        {
            _engine.DecisionExecution.Release();
        }
    }

    /// <summary>Decisions use a single device. Only CUDA Clef-2 GGUF attaches a bounded expert cache.</summary>
    internal static void ValidateMemory(MemoryPolicy policy, DeviceKind device, bool gguf)
    {
        if (policy.Mode == "split" || policy.SplitMode is not null || policy.SplitRatios is not null)
            throw new NotSupportedException("Decision models run on one device. A split is unavailable.");
        if (policy.RamLimitBytes.HasValue || policy.RamReserveBytes > 0 || policy.PinnedRamLimitBytes.HasValue
            || device.IsGpu && policy.ConstrainsVram)
            throw new NotSupportedException(PrimaryModelAdmission.MissingProfile(Modality.Decision));

        // Nemotron projects the readout against label rows on the host. Clef also normalizes
        // and pools option spans on the host even when the trunk runs on the device.
        if (!policy.AllowsCpuCompute)
            throw new NotSupportedException("Decision heads require CPU computation. Enable cpuCompute to use this model.");

        bool offload = gguf && device.IsCuda;
        if (policy.Mode == "offload" && !offload)
            throw new NotSupportedException("Only a CUDA Clef-2 GGUF decision supports expert offload.");
        if (offload && (!policy.AllowsCpuOffload || policy.Mode == "gpu"))
            throw new NotSupportedException("CUDA Clef-2 GGUF decisions require host expert offload and CPU computation for cache misses.");
        // Even Nemotron reads embedding and output rows on the host. Its preload can defer individual weights.
        if (!policy.AllowsStorage)
            throw new NotSupportedException("This decision model cannot guarantee execution without rereading mapped weights. Storage offload is disabled.");
        if (device.IsGpu && (!policy.AllowsCpuOffload || policy.Mode == "gpu"))
            throw new NotSupportedException("This decision model cannot guarantee GPU-resident weights with CPU offload disabled.");
    }

    private string ReleasePath(string path, IBackend backend)
    {
        if (IsGguf(path) || Directory.Exists(path) || Path.GetDirectoryName(path) is not string parent) return path;
        if (File.Exists(path)) return parent;
        // A removed file still belongs to its release. A missing nested directory must never select its parent.
        if (_models.TryGetValue(parent, out CachedDecision? cached)
            && cached.Files.Any(file => FileSystemPathIdentity.Comparer.Equals(file.Source, path)))
        {
            Retire(parent, backend);
            throw new FileNotFoundException($"Decision release file '{path}' was removed.", path);
        }
        return path;
    }

    private IDecisionPipeline Open(string dir, IBackend backend, CancellationToken cancel)
    {
        DecisionCheckpointFile[] files;
        try { files = DecisionCheckpointFile.Capture(dir); }
        catch
        {
            // A corrupt replacement must not leave the previous release resident.
            try { Retire(dir, backend); }
            catch (Exception) { /* Preserve the release inspection failure. */ }
            throw;
        }
        cancel.ThrowIfCancellationRequested();
        if (_models.TryGetValue(dir, out CachedDecision? cached))
        {
            if (files.AsSpan().SequenceEqual(cached.Files)) return cached.Model;
            Retire(dir, backend);
        }
        IDecisionPipeline loaded = Opener(dir, backend);
        try
        {
            cancel.ThrowIfCancellationRequested();
            if (!files.AsSpan().SequenceEqual(DecisionCheckpointFile.Capture(dir)))
                throw new InvalidOperationException("Decision checkpoint changed during loading. Retry the request.");
            cancel.ThrowIfCancellationRequested();
            _models.Add(dir, new(loaded, files));
            return loaded;
        }
        catch
        {
            try { loaded.Dispose(); }
            catch (Exception) { /* Preserve the cancellation or failure publishing the checkpoint. */ }
            throw;
        }
    }

    // The caller holds both the decision slot and device lease. Drop only this release's explicit preload.
    private void Retire(string dir, IBackend backend)
    {
        if (!_models.Remove(dir, out CachedDecision? cached)) return;
        try
        {
            if (backend.Device.IsGpu && cached.Model is NemotronDecisionPipeline nemotron) nemotron.ReleasePreload(backend);
        }
        finally { cached.Model.Dispose(); }
    }

    /// <summary>Nemotron Decision preloads the trunk for each read. Clef releases keep mapped weights.</summary>
    private static IDecisionPipeline Load(string dir, IBackend backend)
    {
        string config = Path.Combine(dir, "config.json");
        if (DecisionCheckpointFile.IsNemotron(File.Exists(config) ? File.ReadAllText(config) : null))
        {
            // The host widens NVFP4 groups and per-tensor FP8 weights to F16. A device that can hold an NVFP4 group packed keeps it packed and unpacks it per GEMM to the
            // same dense weight (exact), which on the RTX 3060 fits the 8B trunk in under 9 GB; a device that cannot keeps the F16 widening. Nothing is re-quantised at load:
            // ForNvfp4Consumer's fp8 fold rounded each weight once more and gave 3.5 times the probability error on the saved requests (2026-12-16).
            CheckpointOpenOptions options = backend.Device == DeviceKind.Cpu ? new CheckpointOpenOptions() : CheckpointOpenOptions.ForResidentNvfp4([backend]);
            return NemotronDecisionPipeline.Open(dir, options);
        }
        return ClefDecisionPipeline.Open(dir, backend);
    }

    internal static bool IsGguf(string path) => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && !Directory.Exists(path);

    private IDecisionPipeline OpenCheckpoint(string path, IBackend backend) => IsGguf(path) ? LoadGguf(path, backend) : Load(path, backend);

    /// <summary>Opens a <c>clef2</c> GGUF. The file is checked first, from its header: a file that is not a clef2 decision file, or a packed one on the CPU (which multiplies F32
    /// matrices only), is refused before any host RAM is counted. On CUDA the trunk's routed experts do not fit a card, so the load runs on a backend of its own (the offload turns
    /// the weight-cast cache off and preloads the dense weights, which must not happen on the engine's shared backend), keeps the dense weights resident and attaches the same
    /// expert offload a Qwen4 chat load does: a device cache of what the card has left (<c>vram.qwen4ExpertCacheMb</c> sets it), the rest on the host. The pipeline stays cached
    /// with that cache until the service is disposed. The caller holds the device gate.</summary>
    private IDecisionPipeline LoadGguf(string path, IBackend backend)
    {
        Clef2LoadProfile profile = Clef2LoadProfile.Read(path, backend);
        using MemoryReservation admission = profile.Reserve(_engine.HostMemoryProbe());
        admission.RecheckHost(_engine.HostMemoryProbe, default);
        if (backend is not CudaBackend)
        {
            return ClefDecisionPipeline.OpenGguf(path, backend);
        }
        MemoryPolicy? policy = _engine.MemoryPolicy;
        int fixedMb = EngineKnobs.Qwen4ExpertCacheMb.Value;
        if (fixedMb >= 0 && policy?.ExpertCacheVramBytes is long ceiling && ((long)fixedMb << 20) > ceiling)
            throw new ArgumentException("vram.qwen4ExpertCacheMb exceeds the decision expert cache limit. Unset the fixed size or lower it.");
        return OpenOnOwnBackend(backend.Device, own =>
        {
            Qwen4LoadOptions options = new() { HostExpertMissesOnly = policy?.ExpertCacheVramBytes is not null };
            return ClefDecisionPipeline.OpenGguf(path, own, options, trunk =>
            {
                long budget = ExpertBudget(trunk.ExpertOffloadBudgetBytes(), fixedMb, policy);
                MoeExpertOffload offload = ExpertOffloadSetup.Attach(own, trunk,
                    trunk.EnumerateStageDenseGroups(0, trunk.Config.NumLayers, last: true), budget, "[Decision]");
                try
                {
                    // The F32 head and trunk are complete and the device groups have been seeded.
                    // From this point the fresh free readings already exclude their allocations.
                    admission.Dispose();
                    HostMemoryReading room = MemoryReservation.SampleHost(_engine.HostMemoryProbe, default).Available;
                    CudaExpertCache cache = (CudaExpertCache)offload.CacheBase;
                    cache.LimitHostCopies(ExpertHostLimit(room, policy));
                    return offload;
                }
                catch
                {
                    offload.Dispose();
                    throw;
                }
            });
        });
    }

    /// <summary>Optional pinned miss copies must leave room for work that cannot be evicted.
    /// Use physical free memory here, without assuming mapped file pages can be reclaimed.</summary>
    internal static long ExpertHostLimit(HostMemoryReading room, MemoryPolicy? policy)
    {
        long spare = Math.Max(0, (room.AvailableBytes ?? 0) - CudaMoeOffload.HostCopyReserveBytes);
        return Math.Min(spare, Math.Min(room.AvailableCommitBytes ?? long.MaxValue, policy?.ExpertCacheRamBytes ?? long.MaxValue));
    }

    internal static bool IsolateTransient(DeviceKind device, bool gguf) => device.IsGpu && !(device.IsCuda && gguf);

    private IDecisionPipeline OpenOnOwnBackend(DeviceKind device, Func<IBackend, IDecisionPipeline> open)
    {
        IBackend own = BackendFactory.Create(device.ToString());
        try
        {
            if (_engine.MemoryPolicy is { } policy) MemoryDevices.ValidateBackend(own, policy);
            _engine.ApplyVramPolicy(own);
            return new OwnBackendDecisionPipeline(open(own), own);
        }
        catch
        {
            try { own.Dispose(); }
            catch (Exception) { /* Preserve the failure opening the checkpoint. */ }
            throw;
        }
    }

    // The Qwen4 loader's one-byte sentinel admits no experts and keeps the CPU miss path attached.
    internal static long ExpertBudget(long liveBytes, int fixedMb, MemoryPolicy? policy) =>
        Math.Max(1, Math.Min(TextService.Qwen4ExpertCacheBudget(liveBytes, fixedMb), policy?.ExpertCacheVramBytes ?? long.MaxValue));

    /// <summary>Releases all decision pipelines while the caller holds the engine's decision slot.</summary>
    internal void ReleaseCached()
    {
        List<Exception>? failures = null;
        foreach (CachedDecision cached in _models.Values)
        {
            try { cached.Model.Dispose(); }
            catch (Exception error) { (failures ??= []).Add(error); }
        }
        _models.Clear();
        if (failures is not null) throw new AggregateException("Failed to release one or more decision models.", failures);
    }

    /// <summary>Drains active work and releases the cache. The engine can reuse this service after a free.</summary>
    public void Dispose()
    {
        _engine.DecisionExecution.Wait();
        try { ReleaseCached(); }
        finally { _engine.DecisionExecution.Release(); }
    }
}
