namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Where a prefix slot takes its embedding from.</summary>
public enum DexterSegment
{
    /// <summary>A token id (prompt, vision markers, time text).</summary>
    Text = 0,

    /// <summary>A cursor-state row, through the state projection.</summary>
    State = 1,

    /// <summary>A patch of the zoomed crop around the cursor.</summary>
    Fovea = 2,

    /// <summary>A learned head token.</summary>
    Head = 4,

    /// <summary>A patch of the whole frame.</summary>
    Frame = 5,
}
