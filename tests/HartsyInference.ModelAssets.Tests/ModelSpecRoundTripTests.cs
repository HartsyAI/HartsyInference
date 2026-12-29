using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Hartsy.ModelSpec;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class ModelSpecRoundTripTests
{
    [Fact]
    public void RestampPreservesUnknownKeysAndPayloadButReplacesIdentity()
    {
        DirectoryInfo temp = Directory.CreateTempSubdirectory();
        try
        {
            string source = Path.Combine(temp.FullName, "original.safetensors");
            string output = Path.Combine(temp.FullName, "new.safetensors");
            const string json = """
                {"__metadata__":{"modelspec.architecture":"old","hartsy.provider_id":"old","modelspec.prompt_format":"tags",
                "vendor.note":"Ω","modelspec.vendor.test":"opaque","hartsy.future":"preserve","format":"pt"},
                "data":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}
                """;
            byte[] header = Encoding.UTF8.GetBytes(json);
            byte[] payload = [7, 8, 9];
            int length = (header.Length + 7) & ~7;
            byte[] original = [.. BitConverter.GetBytes((long)length), .. header, .. Enumerable.Repeat((byte)32, length - header.Length), .. payload];
            File.WriteAllBytes(source, original);
            PromptProfile profile = new() { Kind = "image", Format = "json", Supports = ["boxes"], Boxes = "yxyx-1000" };
            Dictionary<string, string> metadata = new(profile.ToModelSpecKeys()) { [MetadataKeys.Sha256] = "" };
            SafeTensorsWriter.RewriteMetadata(source, output, metadata);

            byte[] result = File.ReadAllBytes(output);
            int size = checked((int)BitConverter.ToInt64(result));
            using JsonDocument document = JsonDocument.Parse(result.AsMemory(8, size));
            ModelSpecDocument spec = ModelSpecDocument.Parse(document.RootElement.GetProperty("__metadata__").GetRawText());
            Assert.Equal(PromptFormat.Json, profile.ToPromptFacts().Format);
            Assert.Equal(profile.ToPromptFacts().Boxes, spec.Prompt.Boxes);
            Assert.Equal(PromptFormat.Json, spec.Prompt.Format);
            Assert.Null(spec.GetString(MetadataKeys.Architecture));
            Assert.Null(spec.GetString(MetadataKeys.ProviderId));
            Assert.Equal("Ω", spec.GetString("vendor.note"));
            Assert.Equal("opaque", spec.GetString("modelspec.vendor.test"));
            Assert.Equal("preserve", spec.GetString("hartsy.future"));
            Assert.Equal("pt", spec.GetString("format"));
            Assert.Equal(payload, result[(8 + size)..]);
            Assert.Equal("0x" + Convert.ToHexStringLower(SHA256.HashData(payload)), spec.GetString(MetadataKeys.Sha256));
            Assert.Equal(original, File.ReadAllBytes(source));
        }
        finally
        {
            temp.Delete(true);
        }
    }
}
