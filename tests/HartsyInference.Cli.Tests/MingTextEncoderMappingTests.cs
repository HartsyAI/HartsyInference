using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The CLI's <c>--text-encoder</c> feeds the Ling slot for a Ming-Image model and the Qwen slot for every other family.</summary>
public sealed class MingTextEncoderMappingTests
{
    private const string MingConfig = "{\"transformer\": {\"image_model\": \"ming_image\"}}";

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AcquisitionKeepsTheDitAndOnlyTheUnreplacedMingDefaults(bool ling, bool vae)
    {
        CatalogEntry catalog = Assert.IsType<CatalogEntry>(ModelCatalog.Find("ming-image"));
        ModelSpec spec = Spec("ming-image", "local-dit.safetensors") with { Catalog = catalog };
        ParamState parameters = new(Modality.Image);
        if (ling) parameters.Put("text-encoder", "ling-w4a8.safetensors");
        if (vae) parameters.Put("vae", "local-vae.safetensors");

        CatalogEntry required = Assert.IsType<CatalogEntry>(ModelAcquisition.AcquisitionCatalog(spec, parameters));

        List<ModelAsset> expected = [SideModels.MingImageDit02DesignInt8];
        if (!ling) expected.Add(SideModels.MingImageTextEncoder02Int8ConvRot);
        if (!vae) expected.Add(SideModels.MingImageVae);
        Assert.Equal(expected, required.Assets);
        Assert.Same(catalog, spec.Catalog);
        Assert.Equal(3, catalog.Assets.Count);
        Assert.Equal("local-dit.safetensors", spec.LocalPath);
    }

    [Fact]
    public void AcquisitionLeavesOtherFamiliesAndUnrelatedComponentsAlone()
    {
        ModelSpec other = Spec("zimage");
        ParamState parameters = WithTextEncoder("qwen.safetensors");
        parameters.Put("vae", "local-vae.safetensors");
        Assert.Same(other.Catalog, ModelAcquisition.AcquisitionCatalog(other, parameters));

        ModelSpec ming = Spec("ming-image");
        ParamState vision = new(Modality.Image);
        vision.Put("vision-encoder", "vision.safetensors");
        Assert.Same(ming.Catalog, ModelAcquisition.AcquisitionCatalog(ming, vision));
        Assert.Same(ming.Catalog, ModelAcquisition.AcquisitionCatalog(ming, null));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("vae/ming image.safetensors")]
    public void MemoryPlanForwardsTheSameLingOverrideAsGeneration(string? vae)
    {
        MemoryPlanCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<MemoryPlanCommand.Settings>("plan", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        const string encoder = "text encoders/ling-w4a8.safetensors";
        string[] vaeArgs = vae is null ? [] : ["--vae", vae];
        Assert.Equal(0, app.Run(["plan", "--modality", "image", "--model", "ming-image", "--width", "1024",
            "--height", "768", "--text-encoder", encoder, "--ram-limit", "8GiB", .. vaeArgs]));
        Assert.NotNull(parsed);
        MemoryEstimateRequest estimate = parsed.Estimate();
        ParamState generation = WithTextEncoder(encoder);
        if (vae is not null) generation.Put("vae", vae);
        Assert.Equal(GenerationDispatch.BuildImageComponents(generation, Spec("ming-image")), estimate.Components);
        Assert.Equal("8GiB", estimate.Memory!.RamLimit);
        Assert.Null(estimate.Text);
    }

    [Fact]
    public void MemoryPlanPreservesDefaultsAndRejectsInvalidEncoderArguments()
    {
        Assert.Null(new MemoryPlanCommand.Settings { Modality = Modality.Image, Width = 16, Height = 16 }.Estimate().Components);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { TextEncoder = "ling.safetensors" }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Image, Width = 16, Height = 16, TextEncoder = " ",
        }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Image, Width = 16, Height = 16, Vae = "vae.safetensors",
        }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
        {
            Modality = Modality.Image, Width = 16, Height = 16, TextEncoder = "ling.safetensors", Vae = " ",
        }.Estimate());
    }

    [Fact]
    public void TextEncoderMapsToLingForTheMingCatalogEntry()
    {
        ModelSpec spec = Spec(catalogId: "ming-image");

        ComponentOverrides? components = GenerationDispatch.BuildImageComponents(WithTextEncoder("enc.safetensors"), spec);

        Assert.Equal("enc.safetensors", components!.Ling);
        Assert.Null(components.Qwen);
    }

    [Fact]
    public void TextEncoderKeepsTheQwenSlotForAnotherFamily()
    {
        ModelSpec spec = Spec(catalogId: "zimage");

        ComponentOverrides? components = GenerationDispatch.BuildImageComponents(WithTextEncoder("enc.safetensors"), spec);

        Assert.Equal("enc.safetensors", components!.Qwen);
        Assert.Null(components.Ling);
    }

    [Fact]
    public void TextEncoderMapsToLingForARawPathWhoseHeaderIdentifiesMing()
    {
        string folder = Path.Combine(Path.GetTempPath(), "ming-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string file = Path.Combine(folder, "transformer.safetensors");
            WriteHeader(file, ["noise_refiner.0.attention.qkv.weight", "context_refiner.0.attention.qkv.weight", "t_embedder.mlp.0.weight"], MingConfig);
            ModelSpec spec = Spec(catalogId: null, localPath: file);

            ComponentOverrides? components = GenerationDispatch.BuildImageComponents(WithTextEncoder("enc.safetensors"), spec);

            Assert.Equal("enc.safetensors", components!.Ling);
            Assert.Null(components.Qwen);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void NoOverridesGivesNull()
    {
        Assert.Null(GenerationDispatch.BuildImageComponents(new ParamState(Modality.Image), Spec(catalogId: "ming-image")));
    }

    private static ParamState WithTextEncoder(string path)
    {
        ParamState parameters = new(Modality.Image);
        parameters.Put("text-encoder", path);
        return parameters;
    }

    private static ModelSpec Spec(string? catalogId, string? localPath = null) => new()
    {
        Requested = catalogId ?? "raw",
        Modality = Modality.Image,
        Catalog = catalogId is null ? null : new CatalogEntry
        {
            Id = catalogId,
            Modality = Modality.Image,
            DisplayName = catalogId,
            Architecture = "test",
            Status = ModelStatus.Structural,
        },
        LocalPath = localPath,
    };

    /// <summary>A header-only safetensors file: one 4-byte slot per tensor, and the named <c>config</c> metadata.</summary>
    private static void WriteHeader(string file, string[] tensors, string config)
    {
        Dictionary<string, object> header = new(StringComparer.Ordinal);
        for (int index = 0; index < tensors.Length; index++)
        {
            header[tensors[index]] = new { dtype = "F32", shape = new[] { 1 }, data_offsets = new[] { index * 4, index * 4 + 4 } };
        }
        header["__metadata__"] = new Dictionary<string, string> { ["config"] = config };
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        using FileStream stream = File.Create(file);
        using BinaryWriter writer = new(stream);
        writer.Write((long)json.Length);
        writer.Write(json);
        writer.Write(new byte[tensors.Length * 4]);
    }
}
