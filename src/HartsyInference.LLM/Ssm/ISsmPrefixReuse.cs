using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Ssm;

/// <summary>A recurrent model that keeps its last conversation's state, so a follow-up turn whose prompt starts with what the state already
/// holds prefills only the new tokens (<see cref="SsmGenerationPipeline"/> asks it in place of <see cref="ISsmModel.ResetState"/> and
/// <see cref="ISsmModel.ReserveContext"/>).</summary>
public interface ISsmPrefixReuse
{
    /// <summary>Gets the state ready for <paramref name="promptIds"/> with a reply of up to <paramref name="replyTokens"/>: it keeps (or goes
    /// back to) the longest prefix it holds that the prompt starts with, or starts a new sequence sized for the prompt and the reply. Returns
    /// the prompt tokens already in the state; the caller feeds the rest, at least one token.</summary>
    int ReusePrefix(IReadOnlyList<int> promptIds, int replyTokens, IBackend backend);
}
