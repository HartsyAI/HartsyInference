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

    private const string Release4BFolder = "Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer";
    private const string Release9BFolder = "Open-Vision-Banana/final_models/9B/zeroshot/checkpoint-coco86750-w25/transformer";

    /// <summary>A manifest with the release's shape (format plus the shards it lists), for the format and binding cases.</summary>
    private static string Manifest(string format, int shards) =>
        JsonSerializer.Serialize(new
        {
            format,
            shards = Enumerable.Range(1, shards).Select(i => new { name = $"diffusion_pytorch_model-{i:D5}-of-{shards:D5}.safetensors" }),
        });

    // ── The layouts, as the comparison table in the PR lists them ──

    [Fact]
    public void TheCatalogDownloadFolderIsOvb4BByItsName()
    {
        string shard = Layout("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", hidden: 3072, shards: 2, manifest: null);

        ResolvedModelVariant variant = Resolve(shard);

        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, variant.Id);
        Assert.Equal(ModelVariantSource.Filename, variant.Source);
        Assert.Equal([Path.GetFileNameWithoutExtension(Shard1Of2), "OVB-4B-zeroshot"], CheckpointProbe.Read(shard).FileNames);
    }

    [Fact]
    public void TheCatalogDownloadFolderWithItsManifestAndNoConfigIsOvb4BByTheManifest()
    {
        // What the catalog download holds once it fetches the manifest: shards, index and manifest, no config.json.
        string shard = Layout("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", hidden: 3072, shards: 2, ReleaseManifest4B, config: false);

        ResolvedModelVariant variant = Resolve(shard);

        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, variant.Id);
        Assert.Equal(ModelVariantSource.Metadata, variant.Source);
    }

    [Theory]
    [InlineData(Release4BFolder, 3072, 2, "open-vision-banana-4b")]
    [InlineData(Release9BFolder, 4096, 4, "open-vision-banana-9b")]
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

    [Fact]
    public void APlainKleinFileBesideAReleaseManifestStaysKlein()
    {
        string dir = Path.GetDirectoryName(Layout(Release4BFolder, 3072, 2, ReleaseManifest4B))!;
        string klein = Path.Combine(dir, "flux-2-klein-4b.safetensors");
        WriteSafetensors(klein, [("x_embedder.weight", [3072, 128])]);

        ResolvedModelVariant variant = Resolve(klein);

        // The manifest lists the release's shards, not this file, so it is no signature for it.
        Assert.Equal("klein-4b", variant.Id);
        Assert.Empty(CheckpointProbe.Read(klein).ManifestFormats);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, Resolve(Path.Combine(dir, Shard1Of2)).Id);
    }

    [Theory]
    // The same transformer folders without the manifest: nothing names OVB, so the weights' Klein base runs.
    [InlineData(Release4BFolder, 3072, 2, null, "klein-4b")]
    [InlineData("Stable-Diffusion/OpenVisionBanana/OVB-9B-zeroshot/transformer", 4096, 4, null, "klein-9b")]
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
        string withManifest = Layout(Release4BFolder, hidden, 2, ReleaseManifest4B);
        string without = Layout("Other/plain/transformer", hidden, 2, manifest: null);

        Assert.Equal(expected, Resolve(withManifest).Id);
        Assert.Equal(Resolve(without).Id, Resolve(withManifest).Id);
    }

    [Theory]
    // Matched exactly: a different case or a different version is another script's format.
    [InlineData("OPEN_VISIONBANANA.DIFFUSERS_TRANSFORMER_MERGE.V1", true)]
    [InlineData("open_visionbanana.diffusers_transformer_merge.v2", true)]
    [InlineData("someone_else.merge.v2", true)]
    // The right format, but the manifest lists no shards: it names no checkpoint.
    [InlineData("open_visionbanana.diffusers_transformer_merge.v1", false)]
    public void OnlyTheExactFormatListingTheFileIsASignature(string format, bool listShards)
    {
        string manifest = listShards ? Manifest(format, 2) : JsonSerializer.Serialize(new { format });

        Assert.Equal("klein-4b", Resolve(Layout("Klein/merged/transformer", 3072, 2, manifest)).Id);
    }

    [Theory]
    [InlineData("""["open_visionbanana.diffusers_transformer_merge.v1"]""")]
    [InlineData("""{"format": 1, "shards": [{"name": "diffusion_pytorch_model-00001-of-00002.safetensors"}]}""")]
    [InlineData("""{"format": "open_visionbanana.diffusers_transformer_merge.v1", "shards": "diffusion_pytorch_model-00001-of-00002.safetensors"}""")]
    [InlineData("")]
    public void AnUnexpectedShapeIsNoSignature(string manifest)
    {
        Assert.Equal("klein-4b", Resolve(Layout("Klein/merged/transformer", 3072, 2, manifest)).Id);
    }

    [Fact]
    public void AnOversizedManifestIsNotRead()
    {
        string padded = Manifest(Flux2Variants.OpenVisionBananaManifestFormat, 2)[..^1] + ", \"pad\": \"" + new string('x', 70 * 1024) + "\"}";

        Assert.Equal("klein-4b", Resolve(Layout("Klein/huge/transformer", 3072, 2, padded)).Id);
    }

    [Fact]
    public void AManifestResavedWithAByteOrderMarkIsStillRead()
    {
        string shard = Layout(Release4BFolder, 3072, 2, manifest: null);
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(shard)!, CheckpointProbe.MergeManifestFileName), ReleaseManifest4B,
            new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));

        Assert.Equal(0xEF, File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(shard)!, CheckpointProbe.MergeManifestFileName))[0]);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, Resolve(shard).Id);
    }

    // ── Hints ──

    [Fact]
    public void AHintForTheSameOvbVariantResolvesByTheHint()
    {
        string shard = Layout(Release4BFolder, 3072, 2, ReleaseManifest4B);

        ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), ["open-vision-banana-4b"]);

        Assert.Equal(ModelVariantSource.CallerHint, hinted.Source);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, hinted.Id);
    }

    [Theory]
    [InlineData("open-vision-banana-9b")]
    [InlineData("ovb-9b")]
    public void AHintForTheOtherOvbSizeLandsOnTheOvbVariantOfTheBaseTheWeightsMatch(string hint)
    {
        string shard = Layout(Release4BFolder, 3072, 2, ReleaseManifest4B);

        ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), [hint]);

        // The weights are Klein 4B's, so the 9B hint is contradicted, but it still asks for OVB: the 4B's OVB variant.
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, hinted.Id);
        Assert.Equal(ModelVariantSource.Metadata, hinted.Source);
        Assert.Equal(hint, hinted.OverriddenHint);
    }

    [Fact]
    public void AHintForTheOtherOvbSizeWithNoSignatureLeavesTheBase()
    {
        string shard = Layout("Klein/plain/transformer", 3072, 2, manifest: null);

        ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), ["open-vision-banana-9b"]);

        Assert.Equal("klein-4b", hinted.Id);
        Assert.Equal(ModelVariantSource.Structure, hinted.Source);
        Assert.Equal("open-vision-banana-9b", hinted.OverriddenHint);
    }

    [Fact]
    public void AnExplicitKleinHintStillLetsTheManifestNameTheFineTune()
    {
        // The base's own id is what a host that only knows the Klein class sends; the release's manifest then names OVB,
        // as a folder named for it does.
        string shard = Layout(Release4BFolder, 3072, 2, ReleaseManifest4B);

        ResolvedModelVariant hinted = ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), ["klein-4b"]);

        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, hinted.Id);
        Assert.Equal(ModelVariantSource.Metadata, hinted.Source);
        Assert.Null(hinted.OverriddenHint);
    }

    // ── Cache and probe ──

    [Fact]
    public void ResolveSeesAManifestAddedOrRemovedAfterTheFirstAnswer()
    {
        string shard = Layout(Release4BFolder, 3072, 2, manifest: null);
        string manifest = Path.Combine(Path.GetDirectoryName(shard)!, CheckpointProbe.MergeManifestFileName);
        ModelVariantEvidence evidence = new(shard, []);

        Assert.Equal("klein-4b", ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
        File.WriteAllText(manifest, ReleaseManifest4B);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
        File.Delete(manifest);
        Assert.Equal("klein-4b", ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
    }

    [Fact]
    public void ResolveSeesAManifestAddedUnderADirectoryCheckpoint()
    {
        string shard = Layout("Dir/checkpoint-87500-95000-w25/transformer", 3072, 2, manifest: null);
        string checkpoint = Path.Combine(_root, "Dir", "checkpoint-87500-95000-w25");
        string manifest = Path.Combine(Path.GetDirectoryName(shard)!, CheckpointProbe.MergeManifestFileName);
        ModelVariantEvidence evidence = new(checkpoint, []);

        Assert.Equal("klein-4b", ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
        File.WriteAllText(manifest, ReleaseManifest4B);
        Assert.Equal(Flux2Variants.OpenVisionBanana4B.Id, ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
        File.Delete(manifest);
        Assert.Equal("klein-4b", ModelVariantResolver.Resolve(Flux2Variants.Catalog, evidence).Id);
    }

    [Fact]
    public void TheProbeReadsTheManifestBesideAFileAndUnderADirectory()
    {
        string shard = Layout(Release4BFolder, 3072, 2, ReleaseManifest4B);

        Assert.Equal([Flux2Variants.OpenVisionBananaManifestFormat], CheckpointProbe.Read(shard).ManifestFormats);
        Assert.Equal([Flux2Variants.OpenVisionBananaManifestFormat],
            CheckpointProbe.Read(Path.Combine(_root, "Open-Vision-Banana/final_models/4B/zeroshot/checkpoint-87500-95000-w25")).ManifestFormats);
        Assert.Empty(CheckpointProbe.Read(Layout("Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot", 3072, 2, null)).ManifestFormats);
    }

    // ── Vision routing ──

    /// <summary>The spec <c>hartsy vision --model-path ...</c> builds: <c>-m</c> keeps its default (<c>clip</c>, a catalog entry) and
    /// the modality is Vision, as in <c>VisionCommand</c> and the API's vision endpoints.</summary>
    private static global::HartsyInference.Engine.Dispatch.ModelSpec VisionSpec(string path) =>
        global::HartsyInference.Engine.Registry.ModelResolver.Resolve("clip", path, Modality.Vision);

    [Fact]
    public void AReleaseFolderGivenToHartsyVisionByPathRunsThePerceptionTasks()
    {
        string release = Layout(Release4BFolder, 3072, 2, ReleaseManifest4B, detectable: true);
        global::HartsyInference.Engine.Dispatch.ModelSpec spec = VisionSpec(release);

        Assert.Equal(Modality.Vision, spec.Modality);
        Assert.Equal("clip", spec.Catalog?.Id);
        Assert.True(global::HartsyInference.Engine.Features.OvbPerception.Handles(spec));
        // It generates as the release's catalog entry, with its weights.
        global::HartsyInference.Engine.Dispatch.ModelSpec image = global::HartsyInference.Engine.Features.OvbPerception.ImageSpecFor(spec);
        Assert.Equal(Modality.Image, image.Modality);
        Assert.Equal("open-vision-banana-4b", image.Catalog?.Id);
        Assert.Equal(spec.LocalPath, image.LocalPath);
    }

    [Fact]
    public void APlainKleinGivenByPathIsNotOvbAndTheCatalogEntryStillIs()
    {
        string klein = Layout("Klein/plain/transformer", 3072, 2, manifest: null, detectable: true);

        Assert.False(global::HartsyInference.Engine.Features.OvbPerception.Handles(VisionSpec(klein)));
        Assert.True(global::HartsyInference.Engine.Features.OvbPerception.Handles(new global::HartsyInference.Engine.Dispatch.ModelSpec
        {
            Requested = "open-vision-banana-4b",
            Modality = Modality.Vision,
            Catalog = global::HartsyInference.Engine.Registry.ModelCatalog.Find("open-vision-banana-4b"),
        }));
    }

    [Fact]
    public void AnotherAnnotatorGivenByPathStillRoutesAsBefore()
    {
        // A .pth annotator (the architecture sniff would refuse it) and a plain safetensors file that is no diffusion model.
        string dir = Path.Combine(_root, "annotators");
        Directory.CreateDirectory(dir);
        string pth = Path.Combine(dir, "dpt_hybrid-midas-501f0c75.pt");
        File.WriteAllBytes(pth, [0x80, 0x02, 0x7D, 0x71, 0x00, 0x2E]);
        string safetensors = Path.Combine(dir, "depth_anything_v2_vits.safetensors");
        WriteSafetensors(safetensors, [("pretrained.patch_embed.proj.weight", [384, 3, 14, 14])]);

        Assert.False(global::HartsyInference.Engine.Features.OvbPerception.Handles(VisionSpec(pth)));
        Assert.False(global::HartsyInference.Engine.Features.OvbPerception.Handles(VisionSpec(safetensors)));
        Assert.Throws<global::HartsyInference.Engine.Registry.ModelPathNotFoundException>(() => VisionSpec(Path.Combine(dir, "missing.safetensors")));
    }

    private static ResolvedModelVariant Resolve(string shard) =>
        ModelVariantResolver.Classify(Flux2Variants.Catalog, CheckpointProbe.Read(shard), []);

    /// <summary>Writes a diffusers shard set (<c>diffusion_pytorch_model-0000N-of-0000M.safetensors</c> plus its index, a
    /// <c>config.json</c> unless <paramref name="config"/> is false, and the manifest when given) into <paramref name="folder"/> under
    /// the test root; returns the first shard's path, the one SwarmUI passes. <paramref name="detectable"/> adds the modulation tensor
    /// the architecture detector reads, for routes that resolve the family from the file.</summary>
    private string Layout(string folder, int hidden, int shards, string? manifest, bool config = true, bool detectable = false)
    {
        string dir = Path.Combine(_root, folder.Replace('/', Path.DirectorySeparatorChar));
        Directory.CreateDirectory(dir);
        Dictionary<string, string> weightMap = new(StringComparer.Ordinal);
        for (int i = 1; i <= shards; i++)
        {
            string name = $"diffusion_pytorch_model-{i:D5}-of-{shards:D5}.safetensors";
            List<(string, long[])> tensors = i == 1
                ? [("x_embedder.weight", [hidden, 128])]
                : [($"single_transformer_blocks.{i}.norm.weight", [1])];
            if (i == 1 && detectable)
                tensors.Add(("double_stream_modulation_img.linear.weight", [1]));
            WriteSafetensors(Path.Combine(dir, name), tensors);
            foreach ((string tensor, long[] _) in tensors)
                weightMap[tensor] = name;
        }
        File.WriteAllText(Path.Combine(dir, "diffusion_pytorch_model.safetensors.index.json"),
            JsonSerializer.Serialize(new { metadata = new { total_size = 0 }, weight_map = weightMap }));
        if (config)
        {
            File.WriteAllText(Path.Combine(dir, "config.json"),
                $$"""{"_class_name": "Flux2Transformer2DModel", "attention_head_dim": 128, "num_attention_heads": {{hidden / 128}}}""");
        }
        if (manifest is not null)
        {
            File.WriteAllText(Path.Combine(dir, CheckpointProbe.MergeManifestFileName), manifest);
        }
        return Path.Combine(dir, shards == 2 ? Shard1Of2 : Shard1Of4);
    }

    /// <summary>A BF16 safetensors file of zeros holding <paramref name="tensors"/>.</summary>
    private static void WriteSafetensors(string path, IReadOnlyList<(string Name, long[] Shape)> tensors)
    {
        Dictionary<string, object> header = new(StringComparer.Ordinal);
        long offset = 0;
        foreach ((string name, long[] shape) in tensors)
        {
            long bytes = shape.Aggregate(1L, (a, b) => a * b) * 2;
            header[name] = new { dtype = "BF16", shape, data_offsets = new[] { offset, offset + bytes } };
            offset += bytes;
        }
        string json = JsonSerializer.Serialize(header);
        byte[] headerBytes = Encoding.UTF8.GetBytes(json.PadRight((json.Length + 7) / 8 * 8));
        using FileStream stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)headerBytes.Length));
        stream.Write(headerBytes);
        stream.Write(new byte[offset]);
    }
}
