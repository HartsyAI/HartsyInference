using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Recording encoders: a biosignal or sensor recording in, one token per channel and time patch out.</summary>
public interface ISignalService
{
    /// <summary>Filters, windows and encodes <paramref name="request"/>; <paramref name="progress"/> gets one tick per window (<c>Step</c> of <c>TotalSteps</c>).</summary>
    Task<SignalEmbedResult> EmbedAsync(ModelSpec spec, SignalEmbedRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default);
}
