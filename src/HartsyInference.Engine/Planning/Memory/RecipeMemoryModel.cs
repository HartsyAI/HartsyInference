namespace HartsyInference.Engine.Planning.Memory;

/// <summary>What a recipe knows about its own memory that a checkpoint header cannot say: the working memory each phase
/// needs at a given geometry, and which side models it loads beside the checkpoint.</summary>
/// <remarks>Returned from the recipe's <c>DescribeMemory</c> hook. The activation functions must call the SAME
/// formulas the pipeline hands to its planner — a second copy would drift, and an estimate that disagrees with the
/// pipeline routes requests to cards that then run out of memory.</remarks>
public sealed record RecipeMemoryModel
{
    /// <summary>Resolve the image aspect and patch grid before pricing any phase.</summary>
    internal Func<MemoryEstimateRequest, MemoryEstimateRequest>? ResolveGeometry { get; init; }

    /// <summary>The denoise phase's working memory beside the weights, per geometry.</summary>
    public required Func<MemoryEstimateRequest, long> DenoiserActivationBytes { get; init; }

    /// <summary>The decode phase's working memory beside the VAE weights, per geometry; null uses the generic allowance.</summary>
    public Func<MemoryEstimateRequest, long>? VaeActivationBytes { get; init; }

    /// <summary>The dtype a stored denoiser tensor is held in once loaded, for a recipe that narrows on load (an FP32 release run at F16);
    /// null sizes every tensor as stored.</summary>
    public Func<Core.Tensors.DType, Core.Tensors.DType>? DenoiserLoadedDType { get; init; }

    /// <summary>When every component is copied to owned storage, including weights already at the requested
    /// precision, the file views coexist with these copies until the loader closes.</summary>
    public Core.Tensors.DType? StagedWeightType { get; init; }

    /// <summary>Whether explicit retention keeps the denoiser beside other phases.</summary>
    public Func<Core.Memory.Vram.VramPolicy, bool>? RetainDenoiser { get; init; }

    /// <summary>The text encoder the recipe loads when the checkpoint does not bundle one: the files of the build in use, in load
    /// order (a later file's tensor replaces an earlier one of the same name, as when the set is opened).</summary>
    public SideModelSet? TextEncoder { get; init; }

    /// <summary>The VAE the recipe loads when the checkpoint does not bundle one.</summary>
    public ModelAsset? Vae { get; init; }
}
