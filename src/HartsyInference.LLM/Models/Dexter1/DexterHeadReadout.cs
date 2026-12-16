namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>What the heads read from the prefix's final hidden states.</summary>
/// <param name="PointerX">Target x in the unit square.</param>
/// <param name="PointerY">Target y in the unit square.</param>
/// <param name="StatusProbabilities">In progress, complete, impossible.</param>
/// <param name="GestureLogits">One score per <see cref="DexterGesture"/>.</param>
public sealed record DexterHeadReadout(float PointerX, float PointerY, float[] StatusProbabilities, float[] GestureLogits);
