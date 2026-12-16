using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>A language model that rewrites a short image request into the caption an image family is trained on.</summary>
public interface IPromptUpsampler : IDisposable
{
    /// <summary>The caption for <paramref name="prompt"/>, reading <paramref name="references"/> for an edit. The weights are on
    /// <paramref name="backend"/> only during the call.</summary>
    string Upsample(IBackend backend, string prompt, IReadOnlyList<ImageData> references, CancellationToken cancel = default);
}
