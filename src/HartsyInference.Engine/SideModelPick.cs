namespace HartsyInference.Engine;

/// <summary>Why a <see cref="SideModelChoice"/> has the build it has in use.</summary>
public enum SideModelPick
{
    /// <summary>The setting is unset and this is the default build.</summary>
    Default,

    /// <summary>The setting names this build.</summary>
    Named,

    /// <summary>The setting is unset, the default build is not on disk and this older build is: it stands in.</summary>
    LegacyOnDisk,
}
