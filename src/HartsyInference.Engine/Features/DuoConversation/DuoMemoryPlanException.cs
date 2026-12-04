namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>A Duo conversation's memory plan does not fit its devices; the message gives the figures and what to change.</summary>
public sealed class DuoMemoryPlanException(string message) : InvalidOperationException(message)
{
    /// <summary>The plan that was refused.</summary>
    public DuoConversationMemoryPlan? Plan { get; init; }
}
