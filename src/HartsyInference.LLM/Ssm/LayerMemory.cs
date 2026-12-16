using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Ssm;

/// <summary>A few learned rows that one layer's query also attends to; what it reads is scaled and added to the mixer's output.</summary>
/// <param name="Key"><c>[rows, width]</c>, the width being the mixer's query width.</param>
/// <param name="Value"><c>[rows, width]</c>.</param>
/// <param name="Scale">The learned gain of the read.</param>
public sealed record LayerMemory(Tensor Key, Tensor Value, float Scale);
