using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Bernini-R (ByteDance): video generation and editing on plain Wan weights, conditioned by source videos and reference
/// images that join the sequence as tokens. The weights load through <see cref="WanVideoRecipe"/>; this recipe owns the sampling
/// contract and the request rules. Reference: <c>docs/Research/BERNINI_R_ARCHITECTURE.md</c>.</summary>
public sealed class BerniniRecipe : IVideoRecipe
{
    /// <summary>The family id, and the <see cref="WanVideoVariants.Bernini"/> variant id.</summary>
    public const string FamilyId = "bernini-r";

    /// <summary>Catalog id of the Wan 2.1 1.3B build.</summary>
    public const string Small13BId = "bernini-r-1.3b";

    /// <summary>Catalog id of the Wan 2.2 A14B expert pair.</summary>
    public const string A14BId = "bernini-r-a14b";

    private static readonly WanVideoRecipe _wan = new();

    /// <inheritdoc/>
    public string Name => FamilyId;

    /// <inheritdoc/>
    public bool Matches(string familyId) => familyId is not null
        && (familyId.Equals(FamilyId, StringComparison.OrdinalIgnoreCase) || familyId.Equals(Small13BId, StringComparison.OrdinalIgnoreCase)
            || familyId.Equals(A14BId, StringComparison.OrdinalIgnoreCase));

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new() { Kind = "video", Encoders = ["t5"], Format = "text", Negative = "separate" };

    /// <inheritdoc/>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => _wan.PromptWeighting;

    /// <inheritdoc/>
    /// <remarks>The first reference video is the one being edited and later ones are put into it. An init image is the picture of a
    /// one-frame edit.</remarks>
    public VideoFeatures Supports =>
        VideoFeatures.InitImage | VideoFeatures.ReferenceImages | VideoFeatures.ReferenceVideos | VideoFeatures.Lora;

    /// <inheritdoc/>
    public SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, Variants.ResolvedModelVariant? variant) =>
        SamplingCapabilities.ForVideo(FamilyId);

    /// <summary>The reference's defaults (<c>gradio_demo.py</c> <c>BASE_TASK_DEFAULTS</c>); SwarmUI has no class for this model.</summary>
    public VideoDefaults Defaults { get; } = new VideoDefaults
    {
        Steps = 40, CfgScale = 4.0f, Width = 848, Height = 480, Frames = 81, Fps = 16, FlowShift = 5.0f,
    };

    /// <inheritdoc/>
    public VideoConstraints Constraints => _wan.Constraints;

    /// <inheritdoc/>
    public string? RequestRefusal(VideoRequest request, VideoEffectiveSettings settings) =>
        BerniniRequestRules.Refusal(request, settings.Frames);

    /// <inheritdoc/>
    /// <remarks>The guidance chain runs its forwards one after the other on one device, so neither parallel placement applies.</remarks>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.ComponentPlacement;

    /// <inheritdoc/>
    /// <remarks>Sized for the target alone: the estimate's request carries no reference media.</remarks>
    public RecipeMemoryModel? DescribeMemory(CheckpointHeader header) => _wan.DescribeMemory(header);

    /// <inheritdoc/>
    public IVideoRecipePipeline Construct(RecipeContext context) => _wan.ConstructBase(context, familyId: null, inContext: true);
}
