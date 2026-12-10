// STUB (uncommitted, worktree only): stands in for the model core until it lands on the base branch.
using HartsyInference.Core.Backends;

namespace HartsyInference.ThreeD.Models.HairDeck;

public sealed class HairDeckModel : IDisposable
{
    public static HairDeckModel Load(IBackend backend, string modelRoot) =>
        throw new NotImplementedException("HairDeck model core is not on this branch (stub).");

    public HairDeckResult Generate(HairDeckInput input, HairDeckOptions options) =>
        throw new NotImplementedException("HairDeck model core is not on this branch (stub).");

    public void Dispose()
    {
    }
}
