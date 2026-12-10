using System.Text.Json;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The CLI's <c>--text-encoder</c> feeds the Ling slot for a Ming-Image model and the Qwen slot for every other family.</summary>
public sealed class MingTextEncoderMappingTests
{
    private const string MingConfig = "{\"transformer\": {\"image_model\": \"ming_image\"}}";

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
