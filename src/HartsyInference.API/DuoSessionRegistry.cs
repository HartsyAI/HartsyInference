using HartsyInference.Engine.Features.DuoConversation;

namespace HartsyInference.API;

/// <summary>One open Duo conversation and the gate that keeps its calls one at a time: a session runs on one thread at a time, so a second call
/// while one runs is refused rather than queued behind a pull that can take minutes.</summary>
public sealed class DuoSessionEntry(DuoConversationSession session) : IDisposable
{
    public DuoConversationSession Session { get; } = session;

    public SemaphoreSlim Gate { get; } = new(1, 1);

    /// <summary>The decoded audio blocks published so far, in order: a pulled chunk carries block <c>k - 1</c>.</summary>
    public int AudioBlocks { get; set; }

    public void Dispose()
    {
        Session.Dispose();
        Gate.Dispose();
    }
}

/// <summary>Open Duo conversations by id (see <see cref="SessionRegistry{TSession}"/>). Closing one releases what it holds on the devices.</summary>
public sealed class DuoSessionRegistry(TimeSpan idleTimeout)
    : SessionRegistry<DuoSessionEntry>(idleTimeout, static entry =>
    {
        entry.Dispose();
        return ValueTask.CompletedTask;
    });
