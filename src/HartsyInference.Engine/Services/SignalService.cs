using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Recording encoders: a biosignal in, tokens out. The service owns what is the same for every model (validation of the request, one resident encoder per checkpoint
/// file, cancellation, progress, release); the model-specific half sits behind <see cref="ISignalModelFamily"/> and <see cref="ISignalModel"/>. Released with the engine's
/// backend, as the other services that hold device-resident weights are.</summary>
public sealed class SignalService : ISignalService, IDisposable
{
    private readonly InferenceEngine _engine;
    private readonly ISignalModelFamily _family = new UniversalBrainSignalFamily();
    private readonly object _gate = new();
    private readonly Dictionary<string, ISignalModel> _models = new(StringComparer.OrdinalIgnoreCase);

    internal SignalService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public Task<SignalEmbedResult> EmbedAsync(ModelSpec spec, SignalEmbedRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        _family.RequireDevice(request.Device);
        if (request.Channels.Count == 0)
        {
            throw new ArgumentException("The recording has no channels.", nameof(request));
        }
        cancel.ThrowIfCancellationRequested();
        ISignalModel model = GetOrLoad(_family.ResolveCheckpoint(spec));
        cancel.ThrowIfCancellationRequested();
        Action<int, int>? report = progress is null ? null : (done, total) => progress.Report(new StepPreview { Step = done, TotalSteps = total });
        return Task.FromResult(model.Embed(_engine.Backend, request, report, cancel));
    }

    /// <summary>Releases every resident encoder and the checkpoint behind it.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            foreach (ISignalModel model in _models.Values)
            {
                model.Dispose();
            }
            _models.Clear();
        }
    }

    // A load that fails is not remembered: the next request loads again (a file still being copied, memory that was short, a config fixed since).
    private ISignalModel GetOrLoad(string file)
    {
        lock (_gate)
        {
            if (!_models.TryGetValue(file, out ISignalModel? model))
            {
                model = _family.Load(file, _engine.Backend);
                _models[file] = model;
            }
            return model;
        }
    }
}
