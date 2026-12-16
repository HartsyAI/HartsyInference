namespace HartsyInference.LLM.Ssm;

/// <summary>A recurrent model that keeps its last conversation's state, so a follow-up turn whose prompt starts with what the state holds
/// prefills only the new tokens. <see cref="SsmGenerationPipeline"/> asks it in place of <see cref="ISsmModel.ResetState"/> and
/// <see cref="ISsmModel.ReserveContext"/> when the request has a prefix-cache scope (the engine's <c>PrefixCacheScope</c>).</summary>
public interface ISsmPrefixReuse
{
    /// <summary>Gets the state ready for <paramref name="promptIds"/> with a reply of up to <paramref name="replyTokens"/>. Under the same
    /// <paramref name="key"/> it keeps (or goes back to) the longest prefix it holds that the prompt starts with; otherwise it starts a new
    /// sequence sized for the prompt and the reply. Returns the prompt tokens already in the state; the caller feeds the rest, at least
    /// one.</summary>
    int ReusePrefix(IReadOnlyList<int> promptIds, int replyTokens, string key);

    /// <summary>The last <see cref="ReusePrefix"/>'s note when it did more than keep the state: the caches it grew, or why it dropped a held
    /// conversation; null when it kept the state as it was or had none to keep.</summary>
    string? LastReuseNote => null;
}
