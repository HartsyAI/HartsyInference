namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>One decoded step: the gesture and the rows it plays, as typed data only.</summary>
/// <param name="Gesture">What the step expert chose.</param>
/// <param name="Rows">Rows of x, y (unit square), left, right (0 or 1) and scroll (-1, 0 or 1), <c>[rows, 5]</c>.</param>
public sealed record DexterStep(DexterGesture Gesture, float[] Rows);
