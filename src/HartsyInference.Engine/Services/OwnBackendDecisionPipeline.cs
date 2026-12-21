using HartsyInference.Core.Backends;
using HartsyInference.LLM.Decision;

namespace HartsyInference.Engine.Services;

/// <summary>A decision pipeline that runs on a backend of its own instead of the one the caller passes. The decision GGUF's expert offload turns the backend's weight-cast cache off
/// and preloads the dense weights on it; on the engine's shared backend that would change what every other service does on the same device, so the pipeline gets its own
/// (as <c>TextService</c> gives every text model slot) and releases it after the pipeline.</summary>
internal sealed class OwnBackendDecisionPipeline : IDecisionPipeline
{
    private readonly IDecisionPipeline _inner;
    private readonly IBackend _backend;

    /// <summary>Takes ownership of <paramref name="inner"/> and <paramref name="backend"/>; <paramref name="inner"/> was loaded on <paramref name="backend"/>.</summary>
    public OwnBackendDecisionPipeline(IDecisionPipeline inner, IBackend backend)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
    }

    /// <inheritdoc/>
    public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default) => _inner.Decide(_backend, requestJson, cancel);

    /// <inheritdoc/>
    public void Dispose()
    {
        try
        {
            _inner.Dispose();
        }
        finally
        {
            _backend.Dispose();
        }
    }
}
