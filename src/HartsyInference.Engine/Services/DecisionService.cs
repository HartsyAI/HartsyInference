using System.Collections.Concurrent;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Typed decisions behind <c>/v1/systemone</c>. A checkpoint is a Hugging Face directory; one pipeline is cached per directory. Cloudflare Clef
/// is a sharded backbone with <c>joint_head.safetensors</c> and <c>tokenizer.json</c>; NVIDIA Nemotron Decision is one <c>model.safetensors</c> whose
/// <c>config.json</c> names <c>NemotronForDecision</c>, with <c>decision.json</c>.</summary>
public sealed class DecisionService : IDecisionService, IDisposable
{
    private readonly InferenceEngine _engine;
    private readonly ConcurrentDictionary<string, Lazy<IDecisionPipeline>> _models = new(StringComparer.OrdinalIgnoreCase);

    internal DecisionService(InferenceEngine engine) => _engine = engine;

    /// <summary>Opens the pipeline of a release directory; a test replaces it.</summary>
    internal Func<string, IBackend, IDecisionPipeline> Opener { get; set; } = Load;

    /// <inheritdoc/>
    public Task<string> DecideAsync(ModelSpec spec, string requestJson, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestJson);
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass the release directory via the model spec.");
        }
        string dir = Directory.Exists(path) ? path : Path.GetDirectoryName(path)!;
        cancel.ThrowIfCancellationRequested();
        IDecisionPipeline model = Open(dir);
        try
        {
            return Task.FromResult(_engine.GenerateWithVramCleanup(() => model.Decide(_engine.Backend, requestJson, cancel)));
        }
        catch (OutOfVramException first)
        {
            // A full card is a passing state, and the engine's cleanup has just swept the device buffers of every model it holds (their weights come back from the host
            // on their next use, which is how an image generation that ran out of memory recovers). The sweep runs under the device gate, so no other job is inside an op
            // while it happens; nothing is disposed, so a stream that is running keeps its model. Try once more; still full, and the caller gets the error (a 503).
            Logs.Warning($"[Decision] {first.Message} The engine released its device buffers; trying once more.");
            cancel.ThrowIfCancellationRequested();
            return Task.FromResult(_engine.GenerateWithVramCleanup(() => model.Decide(_engine.Backend, requestJson, cancel)));
        }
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
        return ClefDecisionPipeline.Open(dir);
    }
}
