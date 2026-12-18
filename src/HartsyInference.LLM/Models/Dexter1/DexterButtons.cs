namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The columns of a state row (<c>x y click_left click_right scroll</c>) that hold a mouse button, and the one rule for "pressed":
/// any value but zero. These are the cursor's recorded history, read as data; nothing here presses a button.</summary>
public static class DexterButtons
{
    /// <summary>Column of the left button.</summary>
    public const int ClickLeft = 2;

    /// <summary>Column of the right button.</summary>
    public const int ClickRight = 3;

    /// <summary>Both button columns, left first.</summary>
    public static readonly IReadOnlyList<int> ClickDims = [ClickLeft, ClickRight];

    /// <summary>Whether a recorded button value counts as down.</summary>
    public static bool IsDown(float value) => value != 0f;

    /// <summary>Whether column <paramref name="dim"/> of <paramref name="state"/> is down; a row shorter than the column has no such
    /// button.</summary>
    public static bool IsDown(IReadOnlyList<float> state, int dim) => dim < state.Count && IsDown(state[dim]);
}
