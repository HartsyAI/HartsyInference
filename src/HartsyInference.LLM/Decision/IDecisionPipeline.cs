using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Decision;

/// <summary>A typed-decision model behind <c>/v1/systemone</c>: one request body in, one response body out, both JSON text. Cloudflare Clef and
/// NVIDIA Nemotron Decision implement it; <c>DecisionService</c> caches one per checkpoint directory.</summary>
public interface IDecisionPipeline : IDisposable
{
    /// <summary>Answers a <c>/v1/systemone</c> request body with the matching response body.</summary>
    /// <exception cref="ArgumentException">The request is malformed (the API reports it as a 400).</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancel"/> was cancelled; Nemotron checks it before each question and between layers; Clef is one forward pass and checks it once, before it starts.</exception>
    string Decide(IBackend backend, string requestJson, CancellationToken cancel = default);
}
