using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Brain-signal encoders: a recording in, one token per channel and time patch out (Universal Brain, EEG).</summary>
public interface ISignalService
{
    /// <summary>Filters, windows and encodes <paramref name="request"/>.</summary>
    Task<SignalEmbedResult> EmbedAsync(ModelSpec spec, SignalEmbedRequest request, CancellationToken cancel = default);
}
