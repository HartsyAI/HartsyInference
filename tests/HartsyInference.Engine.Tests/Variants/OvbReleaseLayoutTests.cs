using System.Text;
using System.Text.Json;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.Engine.Tests.Variants;

/// <summary>What the engine resolves, with no caller hint, for the Open Vision Banana folder layouts that exist: the catalog's
/// download (<c>OpenVisionBanana/OVB-4B-zeroshot/</c>, shards beside their index), the release as published on Hugging Face
/// (<c>final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer/</c> and the 9B's <c>checkpoint-coco86750-w25</c>), and a
/// copy that keeps the release's <c>transformer/</c> folder under a renamed parent (<c>OVB-9B-zeroshot/transformer/</c>). The shards
/// are tiny stand-ins that carry only the tensor the FLUX.2 structure rule reads, at the Klein 4B or 9B hidden size.</summary>
public sealed class OvbReleaseLayoutTests : IDisposable
{
    private const string Shard1Of2 = "diffusion_pytorch_model-00001-of-00002.safetensors";
    private const string Shard1Of4 = "diffusion_pytorch_model-00001-of-00004.safetensors";

    /// <summary>The release's own <c>merge_manifest.json</c>, byte for byte as published in
    /// <c>final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer/</c> (sha256 23f143e9...).</summary>
    private const string ReleaseManifest4B = """
        {
          "command": [
            "scripts/models/merge_diffusers_transformers.py",
            "--model",
            "final_models/4B/zeroshot/checkpoint-87500",
            "0.75",
            "--model",
            "final_models/4B/zeroshot/checkpoint-95000",
            "0.25",
            "--output",
            "final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer"
          ],
          "created_at_utc": "2026-09-07T01:16:37.517867+00:00",
          "format": "open_visionbanana.diffusers_transformer_merge.v1",
          "ignored_config_fields": [
            "_name_or_path"
          ],
          "inputs": [
            {
              "config_sha256": "c4abcea681b0412dceabf0ff9af603a87fcb77629964ae134be630a35861bc4f",
              "index_sha256": "d7fd9ef8cfa0b60d804f043f0660c21e23c7d8787f7301c45d804f88479fc6c1",
              "normalized_weight": 0.75,
              "requested_weight": 0.75,
              "transformer": "final_models/4B/zeroshot/checkpoint-87500/transformer"
            },
            {
              "config_sha256": "c4abcea681b0412dceabf0ff9af603a87fcb77629964ae134be630a35861bc4f",
              "index_sha256": "d7fd9ef8cfa0b60d804f043f0660c21e23c7d8787f7301c45d804f88479fc6c1",
              "normalized_weight": 0.25,
              "requested_weight": 0.25,
              "transformer": "final_models/4B/zeroshot/checkpoint-95000/transformer"
            }
          ],
          "method": "convex_weighted_average",
          "output": "final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer",
          "shards": [
            {
              "name": "diffusion_pytorch_model-00001-of-00002.safetensors",
              "size_bytes": 9876047152
            },
            {
              "name": "diffusion_pytorch_model-00002-of-00002.safetensors",
              "size_bytes": 5626151600
            }
          ],
          "tensor_count": 169
        }
        """;

    /// <summary>The 9B's, from <c>final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer/</c> (sha256 96deb0b2...).</summary>
    private const string ReleaseManifest9B = """
        {
          "command": [
            "scripts/models/merge_diffusers_transformers.py",
            "--model",
            "final_models/9B/zeroshot/checkpoint-100000",
            "0.75",
            "--model",
            "final_models/9B/zeroshot/checkpoint-86750",
            "0.25",
            "--output",
            "final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer"
          ],
          "created_at_utc": "2026-09-06T23:03:40.724835+00:00",
          "format": "open_visionbanana.diffusers_transformer_merge.v1",
          "ignored_config_fields": [
            "_name_or_path"
          ],
          "inputs": [
            {
              "config_sha256": "1888202a489a54191689c61260bf88a2397a0cac6e2cfcf5d18616ab13f9ac12",
              "index_sha256": "235a30e4d3ac93b6eaf483fe690af3d302d18b9e883878695fa60aff5ff0818b",
              "normalized_weight": 0.75,
              "requested_weight": 0.75,
              "transformer": "final_models/9B/zeroshot/checkpoint-100000/transformer"
            },
            {
              "config_sha256": "1888202a489a54191689c61260bf88a2397a0cac6e2cfcf5d18616ab13f9ac12",
              "index_sha256": "235a30e4d3ac93b6eaf483fe690af3d302d18b9e883878695fa60aff5ff0818b",
              "normalized_weight": 0.25,
              "requested_weight": 0.25,
              "transformer": "final_models/9B/zeroshot/checkpoint-86750/transformer"
            }
          ],
          "method": "convex_weighted_average",
          "output": "final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer",
          "shards": [
            {
              "name": "diffusion_pytorch_model-00001-of-00004.safetensors",
              "size_bytes": 9804206048
            },
            {
              "name": "diffusion_pytorch_model-00002-of-00004.safetensors",
              "size_bytes": 9797913704
            },
            {
              "name": "diffusion_pytorch_model-00003-of-00004.safetensors",
              "size_bytes": 9596584288
            },
            {
              "name": "diffusion_pytorch_model-00004-of-00004.safetensors",
              "size_bytes": 7115649136
            }
          ],
          "tensor_count": 233
        }
        """;

    private readonly string _root = Path.Combine(Path.GetTempPath(), $"ovb-layouts-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [Fact]
    public void TheCatalogDownloadFolderIsOvb4BByItsName()
    {
        string shard = Layout("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", hidden: 3072, shards: 2, manifest: null);

        ResolvedModelVariant variant = Resolve(shard);

        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, variant.Id);
        Assert.Equal(ModelVariantSource.Filename, variant.Source);
        Assert.Equal([Path.GetFileNameWithoutExtension(Shard1Of2), "OVB-4B-zeroshot"], CheckpointProbe.Read(shard).FileNames);
    }

    [Theory]
    [InlineData("Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, "open-vision-banana-4b")]
    [InlineData("Open-Vision-Banana/final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer", 4096, 4, "open-vision-banana-9b")]
    public void TheReleaseFolderAsPublishedIsOvbByItsManifestAndSizedByTheWeights(string folder, int hidden, int shards, string expected)
    {
        string shard = Layout(folder, hidden, shards, hidden == 3072 ? ReleaseManifest4B : ReleaseManifest9B);

        ResolvedModelVariant variant = Resolve(shard);

        Assert.Equal(expected, variant.Id);
        Assert.Equal(ModelVariantSource.Metadata, variant.Source);
        Assert.Contains("merge_manifest.json format 'open_visionbanana.diffusers_transformer_merge.v1'", variant.Evidence, StringComparison.Ordinal);
        // No name carries "ovb": the shard folder is "transformer" and its parent holds no model_index.json.
        Assert.DoesNotContain(CheckpointProbe.Read(shard).FileNames, name => name.Contains("ovb", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void ARenamedParentKeepingTheTransformerFolderIsOvbByTheManifest()
    {
        string shard = Layout("Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer", hidden: 4096, shards: 4, ReleaseManifest9B);

        ResolvedModelVariant variant = Resolve(shard);

        Assert.Equal(Flux2Variants.OpenVisionBanana9B.Id, variant.Id);
        Assert.Equal(ModelVariantSource.Metadata, variant.Source);
    }

    [Theory]
    // The same transformer folders without the manifest: nothing names OVB, so the weights' Klein base runs.
    [InlineData("Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, null, "klein-4b")]
    [InlineData("Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer", 4096, 4, null, "klein-9b")]
    // Another merge script's manifest names nothing.
    [InlineData("Klein/merged/transformer", 3072, 2, """{"format": "someone_else.merge.v2"}""", "klein-4b")]
    // A malformed manifest is ignored, not fatal.
    [InlineData("Klein/merged/transformer", 4096, 4, "{ not json", "klein-9b")]
    public void WithoutTheReleaseManifestTheKleinBaseRuns(string folder, int hidden, int shards, string? manifest, string expected)
    {
        Assert.Equal(expected, Resolve(Layout(folder, hidden, shards, manifest)).Id);
    }

    [Theory]
    // FLUX.2 dev's structure (hidden 6144): the release's manifest beside it changes nothing, since OVB is no child of dev.
    [InlineData(6144, "dev")]
    // A hidden size no FLUX.2 variant has: still the family default, as without the manifest.
    [InlineData(1024, "klein-4b")]
    public void TheManifestOnlyNarrowsTheBaseTheWeightsPicked(int hidden, string expected)
    {
        string withManifest = Layout("Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", hidden, 2, ReleaseManifest4B);
        string without = Layout("Other/plain/transformer", hidden, 2, manifest: null);

        Assert.Equal(expected, Resolve(withManifest).Id);
        Assert.Equal(Resolve(without).Id, Resolve(withManifest).Id);
    }

    [Theory]
    // Matched exactly: a different case or a different version is another script's format.
    [InlineData("""{"format": "OPEN_VISIONBANANA.DIFFUSERS_TRANSFORMER_MERGE.V1"}""")]
    [InlineData("""{"format": "open_visionbanana.diffusers_transformer_merge.v2"}""")]
    // An unexpected shape is no signature.
    [InlineData("""["open_visionbanana.diffusers_transformer_merge.v1"]""")]
    [InlineData("""{"format": 1}""")]
    [InlineData("")]
    public void OnlyTheExactFormatStringIsASignature(string manifest)
    {
        Assert.Equal("klein-4b", Resolve(Layout("Klein/merged/transformer", 3072, 2, manifest)).Id);
    }

    [Fact]
    public void AnOversizedManifestIsNotRead()
    {
        string padded = "{\"format\": \"open_visionbanana.diffusers_transformer_merge.v1\", \"pad\": \"" + new string('x', 70 * 1024) + "\"}";

        Assert.Equal("klein-4b", Resolve(Layout("Klein/huge/transformer", 3072, 2, padded)).Id);
    }

    [Fact]
    public void ACallerHintForAnotherVariantStillWinsOverTheManifest()
    {
        string shard = Layout("Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, ReleaseManifest4B);

        ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), ["open-vision-banana-4b"]);

        Assert.Equal(ModelVariantSource.CallerHint, hinted.Source);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, hinted.Id);
    }

    [Fact]
    public void TheProbeReadsTheManifestBesideAFileAndUnderADirectory()
    {
        string shard = Layout("Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer", 3072, 2, ReleaseManifest4B);

        Assert.Equal([Flux2Variants.OpenVisionBananaManifestFormat], CheckpointProbe.Read(shard).ManifestFormats);
        Assert.Equal([Flux2Variants.OpenVisionBananaManifestFormat],
            CheckpointProbe.Read(Path.Combine(_root, "Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25")).ManifestFormats);
        Assert.Empty(CheckpointProbe.Read(Layout("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", 3072, 2, null)).ManifestFormats);
    }

    private static ResolvedModelVariant Resolve(string shard) =>
        ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), []);

    /// <summary>Writes a diffusers shard set (<c>diffusion_pytorch_model-0000N-of-0000M.safetensors</c> plus its index, and the
    /// manifest when given) into <paramref name="folder"/> under the test root; returns the first shard's path, the one SwarmUI passes.</summary>
    private string Layout(string folder, int hidden, int shards, string? manifest)
    {
        string dir = Path.Combine(_root, folder.Replace('/', Path.DirectorySeparatorChar));
        Directory.CreateDirectory(dir);
        Dictionary<string, string> weightMap = new(StringComparer.Ordinal);
        for (int i = 1; i <= shards; i++)
        {
            string name = $"diffusion_pytorch_model-{i:D5}-of-{shards:D5}.safetensors";
            (string tensor, long[] shape) = i == 1 ? ("x_embedder.weight", new long[] { hidden, 128 }) : ($"single_transformer_blocks.{i}.norm.weight", new long[] { 1 });
            WriteSafetensors(Path.Combine(dir, name), tensor, shape);
            weightMap[tensor] = name;
        }
        File.WriteAllText(Path.Combine(dir, "diffusion_pytorch_model.safetensors.index.json"),
            JsonSerializer.Serialize(new { metadata = new { total_size = 0 }, weight_map = weightMap }));
        if (manifest is not null)
        {
            File.WriteAllText(Path.Combine(dir, CheckpointProbe.MergeManifestFileName), manifest);
        }
        return Path.Combine(dir, shards == 2 ? Shard1Of2 : Shard1Of4);
    }

    /// <summary>A one-tensor BF16 safetensors file of zeros.</summary>
    private static void WriteSafetensors(string path, string tensor, long[] shape)
    {
        long bytes = shape.Aggregate(1L, (a, b) => a * b) * 2;
        string json = JsonSerializer.Serialize(new Dictionary<string, object>
        {
            [tensor] = new { dtype = "BF16", shape, data_offsets = new[] { 0L, bytes } },
        });
        byte[] header = Encoding.UTF8.GetBytes(json.PadRight((json.Length + 7) / 8 * 8));
        using FileStream stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)header.Length));
        stream.Write(header);
        stream.Write(new byte[bytes]);
    }
}
