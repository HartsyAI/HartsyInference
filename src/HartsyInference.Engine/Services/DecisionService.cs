using System.Collections.Concurrent;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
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
    private readonly ConcurrentDictionary<string, Lazy<IDecisionPipeline>> _models = new(StringComparer.OrdinalIgnoreCase);

    internal DecisionService(InferenceEngine engine)
    {
        _engine = engine;
        Opener = OpenCheckpoint;
    }

    /// <summary>Opens the pipeline of a release directory; a test replaces it.</summary>
    internal Func<string, IBackend, IDecisionPipeline> Opener { get; set; }

    /// <inheritdoc/>
    public Task<string> DecideAsync(ModelSpec spec, string requestJson, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestJson);
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass the release directory via the model spec.");
        }
        // A GGUF file is the checkpoint itself; any other file names the directory it sits in.
        string dir = Directory.Exists(path) || IsGguf(path) ? path : Path.GetDirectoryName(path)!;
        cancel.ThrowIfCancellationRequested();
        // Under the device gate, like a generation, so neither a load nor a decision runs inside another job's op. A card that is full answers OutOfVramException (a 503) and
        // nothing is swept or evicted: other models' device buffers include state that does not come back from a checkpoint, and the caller can try again when the card has room.
        IBackend backend = _engine.Backend;
        return Task.FromResult(_engine.RunUnderDeviceGate(() => Open(dir).Decide(backend, requestJson, cancel)));
    }

    /// <summary>The cached pipeline of <paramref name="dir"/>.</summary>
    private IDecisionPipeline Open(string dir)
    {
        // One load per directory, even when two requests arrive together; a load that fails is not kept, so the next request tries again.
        Lazy<IDecisionPipeline> entry = _models.GetOrAdd(dir, d => new Lazy<IDecisionPipeline>(() => Opener(d, _engine.Backend), LazyThreadSafetyMode.ExecutionAndPublication));
        try
        {
            return entry.Value;
        }
        catch
        {
            _models.TryRemove(new KeyValuePair<string, Lazy<IDecisionPipeline>>(dir, entry));
            throw;
        }
    }

    /// <summary>Releases every cached pipeline and the checkpoint mappings behind it.</summary>
    public void Dispose()
    {
        foreach (Lazy<IDecisionPipeline> entry in _models.Values)
        {
            if (entry.IsValueCreated) entry.Value.Dispose();
        }
        _models.Clear();
    }

    /// <summary>Picks the backend from the <c>architectures</c> of <c>config.json</c>: <c>NemotronForDecision</c> is Nemotron Decision, a release that carries
    /// <c>joint_head.safetensors</c> is Clef; any other directory is refused, naming its architecture.</summary>
    private static IDecisionPipeline Load(string dir, IBackend backend)
    {
        string configPath = Path.Combine(dir, "config.json");
        string[] architectures = File.Exists(configPath) ? HfCheckpointDirectory.ReadArchitectures(File.ReadAllText(configPath)) : [];
        if (architectures.Contains(NemotronDecisionConfig.Architecture, StringComparer.Ordinal))
        {
            // The host widens NVFP4 groups and per-tensor FP8 weights to F16. A device that can hold an NVFP4 group packed keeps it packed and unpacks it per GEMM to the
            // same dense weight (exact), which on the RTX 3060 fits the 8B trunk in under 9 GB; a device that cannot keeps the F16 widening. Nothing is re-quantised at load:
            // ForNvfp4Consumer's fp8 fold rounded each weight once more and gave 3.5 times the probability error on the saved requests (2026-12-16).
            CheckpointOpenOptions options = backend.Device == DeviceKind.Cpu ? new CheckpointOpenOptions() : CheckpointOpenOptions.ForResidentNvfp4([backend]);
            return NemotronDecisionPipeline.Open(dir, options);
        }
        return ClefDecisionPipeline.Open(dir, backend);
    }

    private static bool IsGguf(string path) => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && File.Exists(path);

    private IDecisionPipeline OpenCheckpoint(string path, IBackend backend) => IsGguf(path) ? LoadGguf(path, backend) : Load(path, backend);

    /// <summary>Opens a <c>clef2</c> GGUF. The file is checked first, from its header: a file that is not a clef2 decision file, or a packed one on the CPU (which multiplies F32
    /// matrices only), is refused before any host RAM is counted. On CUDA the trunk's routed experts do not fit a card, so the load runs on a backend of its own (the offload turns
    /// the weight-cast cache off and preloads the dense weights, which must not happen on the engine's shared backend), keeps the dense weights resident and attaches the same
    /// expert offload a Qwen4 chat load does: a device cache of what the card has left (<c>vram.qwen4ExpertCacheMb</c> sets it), the rest on the host. The pipeline stays cached
    /// with that cache until the service is disposed. The caller holds the device gate.</summary>
    private IDecisionPipeline LoadGguf(string path, IBackend backend)
    {
        ClefDecisionPipeline.CheckGguf(path, backend);
        TextService.EnsureRamHeadroomForQwen4Load(path, backend);
        if (backend is not CudaBackend)
        {
            return ClefDecisionPipeline.OpenGguf(path, backend);
        }
        IBackend own = BackendFactory.Create(_engine.BackendSelector);
        try
        {
            _engine.ApplyVramPolicy(own);
            ClefDecisionPipeline pipeline = ClefDecisionPipeline.OpenGguf(path, own, new Qwen4LoadOptions(), trunk =>
            {
                long budget = TextService.Qwen4ExpertCacheBudget(trunk.ExpertOffloadBudgetBytes(), EngineKnobs.Qwen4ExpertCacheMb.Value);
                return ExpertOffloadSetup.Attach(own, trunk, trunk.EnumerateStageDenseGroups(0, trunk.Config.NumLayers, last: true), budget, "[Decision]");
            });
            return new OwnBackendDecisionPipeline(pipeline, own);
        }
        catch
        {
            own.Dispose();
            throw;
        }
    }
}
