namespace HartsyInference.ThreeD.Io;

/// <summary>One VRM preset's contribution to a mesh node's morph target, with weight in [0, 1].</summary>
public readonly record struct VrmMorphBinding(string Preset, int Node, int Index, float Weight = 1f);
