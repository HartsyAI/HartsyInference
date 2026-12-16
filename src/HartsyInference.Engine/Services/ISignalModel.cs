using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>One loaded recording encoder behind <see cref="SignalService"/>: the model-specific half of a request. A new biosignal or sensor model adds its own
/// <see cref="ISignalModelFamily"/> and implementation of this, and nothing in the service or in the shared request and result types changes.</summary>
internal interface ISignalModel : IDisposable
{
    /// <summary>Encodes <paramref name="request"/> and returns its tokens; <paramref name="progress"/> gets (windows done, windows total) after each window, and
    /// <paramref name="cancel"/> is checked between windows.</summary>
    SignalEmbedResult Embed(IBackend backend, SignalEmbedRequest request, Action<int, int>? progress, CancellationToken cancel);
}
