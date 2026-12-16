namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>What the status head says about the instruction; the order is the checkpoint's output order.</summary>
public enum DexterTaskStatus
{
    /// <summary>Still working on it.</summary>
    InProgress = 0,

    /// <summary>Done.</summary>
    Complete = 1,

    /// <summary>Cannot be done on this screen.</summary>
    Impossible = 2,
}
