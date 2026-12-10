using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>FLUX.3 Klein vs Klein Base. BFL's "Klein" is the step-distilled build, a flow map whose <c>ref_time_in</c> embeds
/// the time each step jumps to, so its weights prove it and nothing else may select it. "Klein Base" is undistilled.</summary>
public static class Flux3Variants
{
    /// <summary>The tensor the converter's flow-map check reads, once its transformer prefix is stripped.</summary>
    private const string FlowMapTensor = "ref_time_in.in_layer.weight";

    /// <summary>The same tensor in a diffusers <c>transformer/</c> folder.</summary>
    private const string DiffusersFlowMapTensor = "target_timestep_embedder.linear_1.weight";

    /// <summary>FLUX.3 Klein Base: guided sampling, ComfyUI template 25 steps at CFG 3.5 (default).</summary>
    public static ModelVariant Base { get; } = new ModelVariant { Id = "base", DisplayName = "FLUX.3 Klein Base" };

    /// <summary>FLUX.3 Klein, the step-distilled flow-map build: 4–16 steps at CFG 1.</summary>
    public static ModelVariant Distilled { get; } = new ModelVariant
    {
        Id = "distilled",
        DisplayName = "FLUX.3 Klein",
        HintAliases = ["sd", "step-distilled"],
        StructuralMatch = probe => probe.Keys.Any(key => CheckpointConvertUtils.StripTransformerPrefix(key) is FlowMapTensor or DiffusersFlowMapTensor),
        StructureRequired = true,
    };

    /// <summary>The catalog <see cref="Flux3Recipe"/> declares.</summary>
    public static ModelVariantCatalog Catalog { get; } = new ModelVariantCatalog("flux3", Base, [Distilled, Base]);
}
