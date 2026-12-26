namespace HartsyInference.Voice.Turns.Fish;

/// <summary>Realtime1-Mini ATD classes in the checkpoint's turn_token_ids order.</summary>
public enum FishTurnToken
{
    /// <summary>The caller is quiet.</summary>
    Silent,

    /// <summary>The caller is speaking without a new turn event.</summary>
    Speaking,

    /// <summary>Another person is speaking.</summary>
    ThirdParty,

    /// <summary>The caller takes the floor.</summary>
    Taken,

    /// <summary>The caller acknowledges the assistant without interrupting.</summary>
    Backchannel,

    /// <summary>The caller may have finished speaking.</summary>
    EagerEnd,

    /// <summary>The caller continues after a possible end.</summary>
    Resumed,

    /// <summary>The caller has finished speaking.</summary>
    End
}
