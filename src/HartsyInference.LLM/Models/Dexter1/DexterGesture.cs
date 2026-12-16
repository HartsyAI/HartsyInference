namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>What the step expert chose for one control step; the order is the checkpoint's output order.</summary>
public enum DexterGesture
{
    /// <summary>Move; release the left button when it was held.</summary>
    Up = 0,

    /// <summary>Press and keep the left button down.</summary>
    Hold = 1,

    /// <summary>One left press on the first row.</summary>
    Click = 2,

    /// <summary>Two left presses, on the first and the third row.</summary>
    DoubleClick = 3,

    /// <summary>One right press on the first row.</summary>
    RightClick = 4,

    /// <summary>Scroll up on the first row.</summary>
    ScrollUp = 5,

    /// <summary>Scroll down on the first row.</summary>
    ScrollDown = 6,
}
