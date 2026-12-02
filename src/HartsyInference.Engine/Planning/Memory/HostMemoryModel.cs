using HartsyInference.Core.Tensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>What a recipe's load does to host memory that a checkpoint header cannot say: which weights it copies into memory
/// of its own (process commit) rather than reading as views of the file.</summary>
/// <remarks>Returned from the recipe's <c>DescribeHostMemory</c> hook, beside and independent of the VRAM description, so declaring
/// a family's host copies never changes how its VRAM is planned. A family that declares nothing is planned with its denoiser mapped
/// and NVFP4 kept packed: a lower bound, which can warn but never refuses a configuration the family can run.</remarks>
public sealed record HostMemoryModel
{
    /// <summary>The dtype the load copies a stored denoiser tensor to (an FP32 or BF16 release narrowed to F16); a dtype it returns
    /// unchanged stays a view of the file. Null copies nothing.</summary>
    public Func<DType, DType>? DenoiserCopiedAs { get; init; }

    /// <summary>The dtype the denoiser's NVFP4 groups are unpacked to at open; null keeps them packed.</summary>
    public DType? DenoiserNvfp4As { get; init; }

    /// <summary>The dtype the text encoder's NVFP4 groups are unpacked to at open; null keeps them packed.</summary>
    public DType? TextEncoderNvfp4As { get; init; }

    /// <summary>Whether a shortfall of these copies refuses the run. Set only where the declaration was checked against a measured run;
    /// otherwise the copies are planned and warned about but never refuse.</summary>
    public bool Refuses { get; init; }
}
