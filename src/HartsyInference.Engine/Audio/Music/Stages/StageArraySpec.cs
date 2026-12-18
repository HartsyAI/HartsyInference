using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Audio;

/// <summary>An array a stage's output holds: its name, element type and rank. The family's own check says what shape and values it may have.</summary>
internal sealed record StageArraySpec(string Name, DType DType, int Rank);
