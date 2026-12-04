using HartsyInference.Engine.Features.DuoConversation;

namespace HartsyInference.Engine.Services;

/// <summary>Duo conversations: open a session over a release (Intent, Realization and the user-speech recogniser), then push user turns and pull
/// 0.708 s assistant chunks from it (see <see cref="DuoConversationSession"/>).</summary>
public interface IDuoConversationService
{
    /// <summary>Opens a conversation; refusals throw before any block runs and leave nothing loaded by the call.</summary>
    /// <exception cref="ArgumentException">The request or its release does not fit Duo (a voice clip, a missing Intent, an off-grid step
    /// count).</exception>
    /// <exception cref="DuoMemoryPlanException">The memory plan does not fit the devices.</exception>
    Task<DuoConversationSession> OpenAsync(DuoConversationRequest request, CancellationToken cancel = default);
}
