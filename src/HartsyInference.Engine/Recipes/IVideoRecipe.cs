using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes;

/// <summary>One video architecture family's construction recipe — the video counterpart of
/// <see cref="IArchitectureRecipe"/>. Keyed on the catalog family slug (e.g. "wan-video", "ltx-video").</summary>
public interface IVideoRecipe
{
    /// <summary>Short recipe name for diagnostics (typically the primary family id).</summary>
    string Name { get; }

    /// <summary>Whether this recipe handles the family identified by <paramref name="familyId"/>.</summary>
    bool Matches(string familyId);

    /// <summary>Builds the video pipeline for <paramref name="context"/>. Cached and reused across requests.</summary>
    IVideoRecipePipeline Construct(RecipeContext context);

    /// <summary>Conditioning this recipe actually applies; the default declares none, so a family that has not been
    /// wired rejects an init image by name instead of generating text-to-video and discarding it silently.</summary>
    VideoFeatures Supports => VideoFeatures.None;

    /// <summary>Memory and multi-device behaviours this recipe actually wires; the default declares none, so a family
    /// nobody has wired reports each configured-but-ignored setting instead of silently doing nothing with it.</summary>
    MemoryCapabilities MemorySupports => MemoryCapabilities.None;

    /// <summary>The memory placements wired by the pipeline that serves this variant.</summary>
    MemoryCapabilities MemorySupportsFor(ResolvedModelVariant? variant, ModelAssets.Checkpoints.CheckpointHeader? header = null) => MemorySupports;

    /// <summary>True when the family refuses the CFG-parallel, DiT-shard and context-parallel placements. The engine refuses them before the
    /// memory report, so a refusing family never reaches the CFG-parallel warning; the recipe re-checks without a warning.</summary>
    bool RefusesUnhonouredPlacements => false;

    /// <summary>Which of SwarmUI's two <c>(word:1.5)</c> mechanisms this family's pipeline actually applies — the
    /// video counterpart of <see cref="IArchitectureRecipe.PromptWeighting"/>, and the source of
    /// <see cref="VideoFeatures.PromptWeighting"/>.</summary>
    Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.None;

    /// <summary>This family's officially recommended sampling settings, used to fill the request tunables the caller
    /// left null. Every recipe declares its own; there is no generic fallback.</summary>
    VideoDefaults Defaults { get; }

    /// <summary>What this family can generate: limits planning validates a request against, which its own defaults satisfy.</summary>
    VideoConstraints Constraints { get; }

    /// <summary>Why this family cannot run a request, when the request and its resolved settings alone show it; null otherwise. Planning
    /// reports it as a blocking issue, before any weight is read. <paramref name="request"/> has <paramref name="settings"/> applied.
    /// The exact-hash profile path (MiniMax-H3) does not ask.</summary>
    string? RequestRefusal(VideoRequest request, VideoEffectiveSettings settings) => null;

    /// <summary>The variants this family ships whose weights alone may not tell them apart; null when it has one.</summary>
    ModelVariantCatalog? Variants => null;

    /// <summary>The conditioning <paramref name="variant"/> of this family applies; the default is the family-level <see cref="Supports"/>.</summary>
    VideoFeatures SupportsFor(ResolvedModelVariant? variant) => Supports;

    /// <summary>The official defaults for <paramref name="variant"/>; the default is the family-level <see cref="Defaults"/>.</summary>
    VideoDefaults DefaultsFor(ResolvedModelVariant? variant) => Defaults;

    /// <summary>The sampler/schedule selection <paramref name="variant"/> accepts; the default is the family table entry.</summary>
    SamplingCapabilities.SamplingSupport SamplingSupportFor(string familyId, ResolvedModelVariant? variant) =>
        SamplingCapabilities.ForVideo(familyId);

    /// <summary>What shapes this family's prompt text: encoder kinds, format, negative handling and what the prompt may
    /// carry. Declared only from a reviewed prompting guide (or the recipe's own encoder construction); the default
    /// declares nothing, and a field left unset was not established, never "no". Generation settings stay in <see cref="Defaults"/>.</summary>
    PromptProfile? Prompt => null;

    /// <summary>The prompt profile of <paramref name="variant"/>; the default is the family-level <see cref="Prompt"/>.
    /// A family overrides it where variants differ, such as a guidance-free build that takes no negative.</summary>
    PromptProfile? PromptFor(ResolvedModelVariant? variant) => Prompt;

    /// <summary>What this family's activations cost at a given geometry, read from the checkpoint header without
    /// loading weights; the default describes nothing and the memory estimate falls back to a generic allowance.</summary>
    /// <remarks>Implementations must call the same formulas the pipeline budgets with, so the estimate a host routes on
    /// and the planner that later places the weights cannot disagree.</remarks>
    Planning.Memory.RecipeMemoryModel? DescribeMemory(ModelAssets.Checkpoints.CheckpointHeader header) => null;

    /// <summary>The host copies this family's load makes; the default declares none, which plans the denoiser as mapped views of its
    /// file. Independent of <see cref="DescribeMemory"/>, so it never changes VRAM planning.</summary>
    Planning.Memory.HostMemoryModel? DescribeHostMemory => null;
}
