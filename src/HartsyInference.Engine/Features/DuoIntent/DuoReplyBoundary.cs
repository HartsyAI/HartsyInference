namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Ends a reply once the Intent has gone back to waiting: four unforced <c>&lt;wait&gt;</c> chunks (2.833 s) after the user's input.
/// Speaking is never capped by a chunk count.</summary>
/// <remarks>inclusionAI/Duo <c>duo/models/intent/reply_boundary.py</c> at 068e357.</remarks>
public sealed class DuoReplyBoundary(int inputChunks)
{
    /// <summary>Unforced waits that end a reply.</summary>
    public const int WaitChunks = 4;

    /// <summary>Consecutive unforced waits after the input.</summary>
    public int Waiting { get; private set; }

    /// <summary>True once the reply has ended.</summary>
    public bool Complete { get; private set; }

    /// <summary>Counts chunk <paramref name="local"/>'s action; returns <see cref="Complete"/>.</summary>
    public bool Observe(int local, string action, bool gated)
    {
        Waiting = local < inputChunks || gated || action != "wait" ? 0 : Waiting + 1;
        Complete = Waiting >= WaitChunks;
        return Complete;
    }
}
