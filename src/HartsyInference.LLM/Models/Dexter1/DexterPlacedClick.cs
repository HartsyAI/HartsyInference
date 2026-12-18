namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>One recorded button press placed on the control grid: which button, the source rows of its press and release (none when it is still
/// held at the end), and the grid steps it covers, from <see cref="FirstStep"/> up to but not including <see cref="StopStep"/>.</summary>
/// <param name="Button">The state column of the button.</param>
/// <param name="PressRow">The source row where the button went down.</param>
/// <param name="ReleaseRow">The source row where it came up, or null when it never did.</param>
/// <param name="FirstStep">The first grid step with the button down.</param>
/// <param name="StopStep">One past the last grid step with the button down.</param>
public sealed record DexterPlacedClick(int Button, int PressRow, int? ReleaseRow, int FirstStep, int StopStep);
