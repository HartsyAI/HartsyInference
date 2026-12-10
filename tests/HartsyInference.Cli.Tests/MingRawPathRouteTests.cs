using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>A raw <c>--model-path</c> to the real Ming-Image DiT, through the CLI's own route up to the family: the model resolver,
/// <c>GenerationDispatch.BuildImageComponents</c>, and the architecture detector. It reads tensor headers only and stops before any
/// weight is loaded. Skipped (never passed) when the file is absent on this machine.</summary>
public sealed class MingRawPathRouteTests
{
    private const string DitPath = @"E:\Models\Ming-Image\diffusion_models\ming_image_0.2_design_int8_convrot.safetensors";

    [PresentFileFact(DitPath)]
    [Trait("Category", "Integration")]
    public void RawModelPath_ToTheMingDit_RoutesToMingImage_AndTextEncoderLandsInTheLingSlot()
    {
        // The CLI passes the model id (none here) and the path; the resolver fills the spec from the path.
        ModelSpec spec = ModelResolver.Resolve(string.Empty, DitPath, Modality.Image);
        Assert.Equal(DitPath, spec.LocalPath);
        Assert.Null(spec.Catalog);

        // The header of the DiT identifies Ming-Image; the detector reads only tensor names and shapes.
        Assert.Equal(ModelArchitecture.MingImage, PipelineFactory.DetectArchitecture(spec.LocalPath!));

        // --text-encoder for this raw path feeds the Ling slot, and leaves the Qwen slot alone.
        ParamState parameters = new(Modality.Image);
        parameters.Put("text-encoder", "ling_mini_2.0.safetensors");
        ComponentOverrides? components = GenerationDispatch.BuildImageComponents(parameters, spec);
        Assert.NotNull(components);
        Assert.Equal("ling_mini_2.0.safetensors", components!.Ling);
        Assert.Null(components.Qwen);
    }
}
