using System.Text.Json;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>Ming-Image is identified by positive header metadata (<c>config.transformer.image_model = ming_image</c>) or by a
/// transformer folder's capability config, on the Z-Image DiT layout. Tensor names alone never decide it: the bf16 and int8 builds
/// differ in names, and <c>comfy_attention</c> is a quantiser artifact.</summary>
public sealed class MingImageHeaderDetectionTests
{
    private const string MingConfig = "{\"transformer\": {\"image_model\": \"ming_image\"}}";
    private const string LocalMingDesignInt8 = @"E:\Models\Ming-Image\diffusion_models\ming_image_0.2_design_int8_convrot.safetensors";
    private const string LocalZImageInt8 = @"E:\Models\SwarmUI\Stable-Diffusion\ZImage\z_image_turbo_int8_convrot.safetensors";
    private const string ZImageLayout0 = "noise_refiner.0.attention.qkv.weight";
    private const string ZImageLayout1 = "context_refiner.0.attention.qkv.weight";
    private const string ZImageLayout2 = "t_embedder.mlp.0.weight";

    private static readonly string[] Layout = [ZImageLayout0, ZImageLayout1, ZImageLayout2, "x_embedder.weight", "layers.0.attention.qkv.weight"];
    private static readonly string[] PadTokens = ["cap_pad_token", "x_pad_token"];
    private static readonly string[] ComfyAttention = ["layers.0.attention.comfy_attention.config", "layers.1.attention.comfy_attention.config"];

    [Fact]
    public void BF16DesignLayerHeaderWithMingMetadataIsMingImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("ming_image_0.2_design_layer_bf16.safetensors",
            Layout.Concat(PadTokens).Append("all_x_embedder.2-1.weight"), MingConfig);

        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void Int8DesignHeaderWithMingMetadataIsMingImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("ming_image_0.2_design_int8_convrot.safetensors", Layout.Concat(ComfyAttention), MingConfig);

        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void ZImageHeaderWithComfyAttentionAndNoMetadataStaysZImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("z_image_turbo_int8_convrot.safetensors", Layout.Concat(PadTokens).Concat(ComfyAttention), null);

        Assert.Equal(ModelArchitecture.ZImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void ZImageHeaderWithPadTokensAndNoMetadataStaysZImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("z_image_bf16.safetensors", Layout.Concat(PadTokens), null);

        Assert.Equal(ModelArchitecture.ZImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void OtherImageModelMetadataIsNotMingImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("other.safetensors", Layout.Concat(PadTokens),
            "{\"transformer\": {\"image_model\": \"z_image\"}}");

        Assert.NotEqual(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void MingMetadataOnAZetaStyleDecNetHeadIsNotMingImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("zeta.safetensors", Layout.Concat(PadTokens).Append("dec_net.0.weight"), MingConfig);

        Assert.NotEqual(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void MingMetadataWithoutTheDiTLayoutIsNotMingImage()
    {
        using TempFolder folder = new();
        string file = folder.WriteHeader("unrelated.safetensors", ["layers.0.weight"], MingConfig);

        Assert.NotEqual(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [Fact]
    public void TransformerFolderCapabilityConfigIdentifiesAnInclusionAiStyleDirectory()
    {
        using TempFolder folder = new();
        string transformer = Path.Combine(folder.Path, "transformer");
        Directory.CreateDirectory(transformer);
        File.WriteAllText(Path.Combine(transformer, "config.json"),
            "{\"alignment_padding_mode\": \"zero_masked\", \"multi_frame_output\": false}");
        string file = folder.WriteHeader(Path.Combine("transformer", "diffusion_pytorch_model.safetensors"), Layout, null);

        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(file));
    }

    [PresentFileFact(LocalMingDesignInt8)]
    [Trait("Category", "Integration")]
    public void LocalMingDesignInt8HeaderIsMingImage()
    {
        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(LocalMingDesignInt8));
    }

    [PresentFileFact(LocalZImageInt8)]
    [Trait("Category", "Integration")]
    public void LocalZImageHeaderStaysZImage()
    {
        Assert.Equal(ModelArchitecture.ZImage, ModelArchitectureDetector.DetectFromFile(LocalZImageInt8));
    }

    /// <summary>A scratch folder deleted on dispose, and a writer for header-only safetensors files.</summary>
    private sealed class TempFolder : IDisposable
    {
        public TempFolder()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "ming-detect-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        public string Path { get; }

        /// <summary>Writes a header with the named tensors (no data bytes are read by the detector) and optional <c>config</c> metadata.</summary>
        public string WriteHeader(string relative, IEnumerable<string> tensors, string? configMetadata)
        {
            Dictionary<string, object> header = new(StringComparer.Ordinal);
            int count = 0;
            foreach (string tensor in tensors)
            {
                // Each tensor gets its own 4-byte slot: the reader rejects overlapping offsets.
                header[tensor] = new { dtype = "F32", shape = new[] { 1 }, data_offsets = new[] { count * 4, count * 4 + 4 } };
                count++;
            }
            if (configMetadata is not null)
            {
                header["__metadata__"] = new Dictionary<string, string> { ["config"] = configMetadata };
            }
            byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
            string file = System.IO.Path.Combine(Path, relative);
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(file)!);
            using FileStream stream = File.Create(file);
            using BinaryWriter writer = new(stream);
            writer.Write((long)json.Length);
            writer.Write(json);
            writer.Write(new byte[count * 4]);
            return file;
        }

        public void Dispose()
        {
            try
            {
                Directory.Delete(Path, recursive: true);
            }
            catch (IOException)
            {
                // Best effort: a scratch folder the OS still holds is left for the temp cleaner.
            }
        }
    }
}
