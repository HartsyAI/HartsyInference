namespace HartsyInference.ThreeD.Io;

/// <summary>Explicit assignments for a self-contained humanoid in its rest pose. Node numbers refer to the input GLB.</summary>
public sealed record VrmAvatar
{
    /// <summary>The model's display name.</summary>
    public required string Name { get; init; }

    /// <summary>Author credits for this avatar, in display order.</summary>
    public required IReadOnlyList<string> Authors { get; init; }

    /// <summary>VRM humanoid slot names mapped to skin joint nodes.</summary>
    public required IReadOnlyDictionary<string, int> Bones { get; init; }

    /// <summary>Optional bindings to existing morph targets. A preset can drive several meshes.</summary>
    public IReadOnlyList<VrmMorphBinding> Expressions { get; init; } = [];
}
