using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Looped;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Services;

/// <summary>One compute device's loaded LLM state owned by <see cref="TextService"/>. A single model/backend/pipeline is not safe for concurrent use, so each slot carries its own lock — but two different slots (e.g. cuda:0 + cpu) can generate at the same time. Exactly one of <see cref="Model"/> / <see cref="SsmModel"/> is set once loaded.</summary>
internal sealed class TextDeviceSlot
{
    /// <summary>Serializes generation on this slot; different slots run concurrently.</summary>
    public SemaphoreSlim Lock { get; } = new SemaphoreSlim(1, 1);

    /// <summary>The compute backend (CPU/CUDA) bound to this slot's device. For a layer-split load this is the LAST stage's backend (logits/sampling live there).</summary>
    public IBackend? Backend { get; set; }

    /// <summary>The other stage backends of a layer-split load (everything except <see cref="Backend"/>). Slot-owned: disposed with the slot, exactly like <see cref="Backend"/>.</summary>
    public List<IBackend>? ExtraStageBackends { get; set; }

    /// <summary>The active layer-split plan, or null for a single-device load.</summary>
    public LlmPlacement? Placement { get; set; }

    /// <summary>The loaded GGUF transformer model, or null when nothing (or an SSM model) is loaded.</summary>
    public GgufLanguageModel? Model { get; set; }

    /// <summary>The generation pipeline built for <see cref="Model"/> on <see cref="Backend"/>.</summary>
    public TextGenerationPipeline? Pipeline { get; set; }

    /// <summary>Tensor-parallel transformer (<c>TensorParallelDegree</c> &gt; 1), or null. Rank backends reuse the layer-split fields: <see cref="Backend"/> = rank 0 (logits/sampling), <see cref="ExtraStageBackends"/> = ranks 1.. — so every existing slot-backend disposal path covers TP unchanged.</summary>
    public TensorParallelTransformer? TpTransformer { get; set; }

    /// <summary>The TP collective communicator (owned; disposed with the slot's model).</summary>
    public ICollectiveComm? TpComm { get; set; }

    /// <summary>The TP checkpoint (weight dict + mmap + tokenizer/template) — must outlive <see cref="TpTransformer"/>, whose rank slices were copied from (and whose embed gathers read) it.</summary>
    public GgufLanguageModel.TpCheckpoint? TpCheckpoint { get; set; }

    /// <summary>The loaded GGUF state-space model (mamba/mamba2/rwkv6/rwkv7), or null for a transformer.</summary>
    public SsmLanguageModel? SsmModel { get; set; }

    /// <summary>The generation pipeline built for <see cref="SsmModel"/> on <see cref="Backend"/>.</summary>
    public SsmGenerationPipeline? SsmPipeline { get; set; }

    /// <summary>The loaded GGUF looped (latent-recurrent) model (Dory), or null. Its <see cref="Pipeline"/> is built over the model's own generation adapter.</summary>
    public LoopedLanguageModel? Looped { get; set; }

    /// <summary>Mapped Inkling 2 decoder and optional in-file image tower.</summary>
    public Inkling2LanguageModel? Inkling2 { get; set; }

    /// <summary>The loaded host reference model (DeepSeek-V4.1, ERNIE-5.5 or Kimi K3.1), or null. Its <see cref="Pipeline"/> is built over the model's own generation adapter. The slot's <see cref="Backend"/> is a CPU backend for DeepSeek-V4.1, and the requested device for ERNIE-5.5 and Kimi K3.1.</summary>
    public IHostReferenceTextModel? HostReference { get; set; }

    /// <summary>The host residency plan the <see cref="HostReference"/> load was admitted under, or null when the free memory was unknown or nothing is loaded.</summary>
    public ResidencyPlan? ResidencyPlan { get; set; }

    /// <summary>The continuous-batching scheduler serving the loaded model, or null when its requests run through <see cref="Pipeline"/>. Owned by the slot: disposed (with <see cref="SchedulerPool"/>) before the model it drives.</summary>
    public DynamicBatchScheduler? Scheduler { get; set; }

    /// <summary>The KV pool <see cref="Scheduler"/> draws from, or null when the model keeps its own sequence storage.</summary>
    public PagedKvPool? SchedulerPool { get; set; }

    /// <summary>The fixed pipeline can run while the drained scheduler still holds its page buffers. Read under the slot lock with no leases.</summary>
    public long RetainedKvBytes => checked((PrefixCache?.BytesUsed ?? 0) + (SchedulerPool?.AllocatedBytes ?? 0));

    private readonly object _leaseGate = new();
    private int _leases;

    /// <summary>Whether a scheduled request is running on this slot without holding <see cref="Lock"/>.</summary>
    public bool HasLeases
    {
        get { lock (_leaseGate) return _leases > 0; }
    }

    /// <summary>Admits one scheduled request. Caller holds <see cref="Lock"/>; the lease is released with <see cref="ExitLease"/> once the request ends.</summary>
    public void EnterLease()
    {
        lock (_leaseGate) _leases++;
    }

    /// <summary>Releases a lease taken by <see cref="EnterLease"/>.</summary>
    public void ExitLease()
    {
        lock (_leaseGate)
        {
            if (--_leases == 0) Monitor.PulseAll(_leaseGate);
        }
    }

    /// <summary>Waits up to <paramref name="timeout"/> for the slot to become free. Cancelling the wait leaves the leases intact.</summary>
    public bool WaitForLeases(TimeSpan timeout, CancellationToken cancel = default)
    {
        DateTime deadline = DateTime.UtcNow + timeout;
        // Register and dispose outside the lock. A cancellation racing the wait must take the
        // same lock so its pulse cannot slip between the token check and Monitor.Wait.
        using CancellationTokenRegistration wake = cancel.UnsafeRegister(static state =>
        {
            object gate = state!;
            lock (gate) Monitor.PulseAll(gate);
        }, _leaseGate);
        lock (_leaseGate)
        {
            while (true)
            {
                cancel.ThrowIfCancellationRequested();
                if (_leases == 0) return true;
                TimeSpan remaining = deadline - DateTime.UtcNow;
                if (remaining <= TimeSpan.Zero) return false;
                Monitor.Wait(_leaseGate, remaining);
            }
        }
    }

    /// <summary>Full path of the currently-loaded model (a GGUF file or a Hugging Face directory), or null if nothing is loaded.</summary>
    public string? LoadedPath { get; set; }

    /// <summary>An explicit keep on any successful load or reuse prevents opportunistic eviction until this model leaves the slot.</summary>
    internal bool KeepUntilUnload { get; set; }

    /// <summary>Caller holds the slot lock or a scheduler lease. Concurrent completions can
    /// only set the flag. Unload clears it under the slot lock after all leases drain.</summary>
    internal void RecordRetention(TextRequest request)
    {
        if (request.Memory?.Retention == "keep") KeepUntilUnload = true;
    }

    /// <summary>A closing scheduler may still own device work after the last caller has left.</summary>
    internal string? SchedulerRefusal => Scheduler is { IsStopping: true, IsLoopAlive: true } ? SchedulerBusy : null;

    /// <summary>The slot must stay intact until the background loop exits.</summary>
    internal string SchedulerBusy => $"The scheduler is stopping on '{LoadedPath}'. Retry once it has drained.";

    /// <summary>A communicator selected before a runtime policy change can still enable peer access.
    /// Only guard reuse of that model. A replacement chooses a new transport when it loads.</summary>
    internal string? CollectiveReuseRefusal(string path) =>
        TpComm?.Transport == "nccl" && EngineKnobs.P2pDisable.Value && SameModelPath(LoadedPath, path)
            ? "The loaded model uses NCCL. vram.p2pDisable=true requires host staging. Unload this model and retry to create a host-staged communicator."
            : null;

    /// <summary>Compare checkpoint paths consistently before preview, reuse, lease waits and replacement.
    /// Keep case and link spelling significant. A different path can select different adjacent sidecars.</summary>
    internal static bool SameModelPath(string? loaded, string? requested) =>
        !string.IsNullOrEmpty(loaded) && !string.IsNullOrEmpty(requested)
        && (string.Equals(loaded, requested, StringComparison.Ordinal)
            || string.Equals(Path.GetFullPath(loaded), Path.GetFullPath(requested), StringComparison.Ordinal));

    /// <summary>Splice vision encoder (gemma3 / qwen2.5-vl / siglip family), or null when text-only / mllama.</summary>
    public IVlmImageEncoder? SpliceVision { get; set; }

    /// <summary>Cross-attention vision encoder (Llama-3.2-Vision), or null when text-only / splice.</summary>
    public MllamaVisionEncoder? MllamaVision { get; set; }

    /// <summary>The loaded MOSS-VL model (text decoder and vision tower on <see cref="Backend"/>), or null. Exclusive of every other
    /// model field: a MOSS-VL load leaves <see cref="Model"/> and <see cref="Pipeline"/> null.</summary>
    public MossVlRuntime? MossVl { get; set; }

    /// <summary>The loaded DeepSeek-OCR-family model (Unlimited-SVG: vision tower and decoder on <see cref="Backend"/>), or null. Exclusive of every
    /// other model field.</summary>
    internal DeepseekOcrRuntime? DeepseekOcr { get; set; }

    /// <summary>A qwen4exp model's Qwen3-VL tower, loaded on the first image; null without a sidecar or for another model.</summary>
    internal Qwen4ImageTower? Qwen4Tower { get; set; }

    /// <summary>The loaded sidecar mmproj path, or null when the model is text-only.</summary>
    public string? VisionPath { get; set; }

    /// <summary>Per-key retained KV sequences for opt-in prefix-cache reuse against <see cref="Pipeline"/>; null
    /// until the first such request on this slot. Bound to <see cref="Model"/>'s weights — disposed and cleared
    /// whenever the slot's model/backend is torn down (reload, explicit unload), never carried over to a
    /// different model.</summary>
    public RetainedSequenceStore? PrefixCache { get; set; }

    /// <summary>The effective <see cref="IBackend.CacheWeightCasts"/> value in force since this slot's backend was
    /// created (whichever request's <c>TextRequest.CacheWeightCasts</c>, if any, happened to be the first on this
    /// slot — or the backend's own default if none did). Read-only after creation: a later request on an
    /// already-loaded slot cannot change it without a reload, so this is what <see cref="TextService.LoadInto"/>'s
    /// early-return compares a mismatched later request against, to log that its own value was ignored.</summary>
    public bool? CacheWeightCastsApplied { get; set; }

    /// <summary>The effective <c>includeRedundantSplits</c> value <see cref="TextService.LoadInto"/> preloaded
    /// weights with for this slot (the single-device path's own <c>TextRequest.PreloadRedundantWeightSplits</c>
    /// decision, or <c>false</c> unconditionally for the sharded/tensor-parallel paths, which never read that
    /// field). Auto may release redundant originals between runs.</summary>
    public bool? PreloadRedundantWeightSplitsApplied { get; set; }

    /// <summary>Only an automatic preload can be reclaimed from an idle slot.</summary>
    internal bool AutomaticProjectionSplits { get; set; }

    /// <summary>The placement the planner chose for the loaded model; null when the planner did not decide the load.</summary>
    public HartsyInference.Engine.Placement.TextPlacement? PlannedPlacement { get; set; }

    /// <summary>The placement the request that loaded the model asked for (null for the setting's default), for the once-per-slot
    /// mismatch log when a later request asks for another.</summary>
    public string? PlacementRequested { get; set; }

    /// <summary>The expert offloads serving the loaded model — one per offloaded stage of a layer split, or a single entry for a
    /// single-device offload; empty unless the planner chose offload. Disposed on unload, before the model they serve.</summary>
    public List<HartsyInference.Core.Moe.MoeExpertOffload> ExpertOffloads { get; } = [];

    /// <summary>Which load-time settings <see cref="TextService.LoadInto"/> has already logged a mismatch for on
    /// this slot (by setting name) — a request's own value keeps being ignored every subsequent call on an
    /// already-loaded slot, so without this a long voice call would repeat the same debug line every turn. Reset
    /// by <c>UnloadSlot</c>, so a reload gets a fresh warning if it mismatches again.</summary>
    public HashSet<string> LoggedSettingMismatches { get; } = [];
}
