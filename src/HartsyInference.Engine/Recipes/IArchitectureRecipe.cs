using HartsyInference.Core.Backends;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes;

/// <summary>One architecture family's construction recipe: it knows which family id it handles (the catalog slug, e.g.
/// "sdxl", "zimage", "chroma", "qwen-image", "krea2") and how to build that family's pipeline from a checkpoint plus
/// any side models. This is the single seam the per-family loaders (lifted from the SwarmUI backend's
/// <c>Generation/*Loader.cs</c>) collapse onto — add a recipe, register it, and the whole engine (CLI, HTTP,
/// extension) can drive that family. The family id keys the registry because most families are not distinguishable by
/// the coarse tensor-signature <c>ModelArchitecture</c> enum; the catalog / caller supplies it.</summary>
public interface IArchitectureRecipe
{
    /// <summary>Short recipe name for diagnostics (typically the primary family id, e.g. "sdxl").</summary>
    string Name { get; }

    /// <summary>Whether this recipe handles the family identified by <paramref name="familyId"/> (a catalog slug).</summary>
    bool Matches(string familyId);

    /// <summary>Builds the pipeline for <paramref name="context"/>. The result is cached and reused across requests.</summary>
    IRecipePipeline Construct(RecipeContext context);

    /// <summary>Composition features this recipe actually applies; the default declares none, so a family that has not
    /// been wired rejects every composition object with a precise error instead of silently ignoring it.</summary>
    ImageFeatures Supports => ImageFeatures.None;

    /// <summary>How many input images (init plus references) this family reads.</summary>
    /// <remarks>Also whether references need an init image. Defaults from <see cref="Supports"/>.</remarks>
    ImageInputLimits InputLimits => ImageInputLimits.DerivedFrom(Supports);

    /// <summary>The input-image limits of <paramref name="variant"/>; the default is the family-level <see cref="InputLimits"/>.</summary>
    ImageInputLimits InputLimitsFor(ResolvedModelVariant? variant) => InputLimits;

    /// <summary>Memory and multi-device behaviours this recipe actually wires; the default declares none, so a family
    /// nobody has wired reports each configured-but-ignored setting instead of silently doing nothing with it.</summary>
    MemoryCapabilities MemorySupports => MemoryCapabilities.None;

    /// <summary>The memory behaviours the pipeline of <paramref name="variant"/> wires; the default is the family-level <see cref="MemorySupports"/>.
    /// A family overrides it where its variants run different pipelines, such as one build that streams its denoiser beside others that preload it.</summary>
    MemoryCapabilities MemorySupportsFor(ResolvedModelVariant? variant) => MemorySupports;

    /// <summary>True when the family refuses the CFG-parallel, DiT-shard and context-parallel placements. The engine refuses them before the
    /// memory report, so a refusing family never reaches the CFG-parallel warning; the recipe re-checks without a warning.</summary>
    bool RefusesUnhonouredPlacements => false;

    /// <summary>Which of SwarmUI's two <c>(word:1.5)</c> mechanisms this family's pipeline actually applies. Read off
    /// ComfyUI's tokenizer for the family and pinned by <c>PromptWeightingModeLedgerTests</c>; declared only once the
    /// pipeline consumes it, because <see cref="ImageFeatures.PromptWeighting"/> derives from this and a declaration
    /// the pipeline ignores would leave the emphasis parens in the prompt as prose.</summary>
    Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.None;

    /// <summary>The weighting mode of <paramref name="variant"/>: a build whose pipeline does not apply emphasis (a perception
    /// model whose prompts carry parentheses as text) answers <see cref="Diffusion.Prompting.PromptWeightingMode.None"/>
    /// even when its family weights; the default is the family-level <see cref="PromptWeighting"/>.</summary>
    Diffusion.Prompting.PromptWeightingMode PromptWeightingFor(ResolvedModelVariant? variant) => PromptWeighting;

    /// <summary>Why <paramref name="variant"/> cannot run <paramref name="prompt"/> (a prompt tag its pipeline refuses), or null when it can.
    /// Asked before a checkpoint loads, so such a tag costs nothing: a <c>&lt;segment:&gt;</c> pass otherwise fails only after the picture
    /// it was to refine. The default refuses nothing.</summary>
    string? PromptRefusalFor(ResolvedModelVariant? variant, string prompt) => null;

    /// <summary>This family's officially recommended sampling settings, used to fill the request tunables the caller
    /// left null. Every recipe declares its own; there is no generic fallback.</summary>
    ImageDefaults Defaults { get; }

    /// <summary>The variants this family ships whose weights alone may not tell them apart; null when it has one.</summary>
    ModelVariantCatalog? Variants => null;

    /// <summary>The features <paramref name="variant"/> of this family applies; the default is the family-level <see cref="Supports"/>.</summary>
    ImageFeatures SupportsFor(ResolvedModelVariant? variant) => Supports;

    /// <summary>The official defaults for <paramref name="variant"/>; the default is the family-level <see cref="Defaults"/>.</summary>
    ImageDefaults DefaultsFor(ResolvedModelVariant? variant) => Defaults;

    /// <summary>The Hugging Face repository of this family's prompt upsampler, or null when it has none.</summary>
    string? PromptUpsamplerRepo => null;

    /// <summary>Opens the prompt upsampler in <paramref name="folder"/> for <paramref name="backend"/> at
    /// <paramref name="precision"/> (<see cref="RequestExtras.PromptUpsamplerPrecision"/>).</summary>
    IPromptUpsampler OpenPromptUpsampler(string folder, IBackend backend, string? precision) =>
        throw new NotSupportedException($"'{Name}' has no prompt upsampler.");

    /// <summary>The reference images of <paramref name="request"/> in the order its prompt names them; the prompt upsampler reads these.</summary>
    IReadOnlyList<ImageData> ReferencesOf(ImageRequest request) => request.ReferenceImages ?? [];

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

    /// <summary><see cref="DescribeMemory"/> for <paramref name="variant"/>; the default is the family-level description. A family
    /// overrides it where a variant's pipeline budgets differently and the header alone cannot tell the variants apart.</summary>
    Planning.Memory.RecipeMemoryModel? DescribeMemoryFor(ResolvedModelVariant? variant, ModelAssets.Checkpoints.CheckpointHeader header) =>
        DescribeMemory(header);

    /// <summary>The host copies the load of <paramref name="variant"/> makes; the default declares none, which plans the denoiser as
    /// mapped views of its file. Independent of <see cref="DescribeMemoryFor"/>, so it never changes VRAM planning.</summary>
    Planning.Memory.HostMemoryModel? DescribeHostMemoryFor(ResolvedModelVariant? variant) => null;
}
