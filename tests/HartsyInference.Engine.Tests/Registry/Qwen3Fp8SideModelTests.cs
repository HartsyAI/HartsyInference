using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The FP8 Qwen3-8B text encoder as a sharded side model: what the catalog and the FLUX.2 recipe name, which build an install
/// ends up with, and a two-shard file in the release's layout loading as one checkpoint. The models root is a temp folder and side-model
/// fetching is off, so a test that would reach the network fails with the missing file instead.</summary>
[Collection("ModelsRootKnob")]
public sealed class Qwen3Fp8SideModelTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-qwen3-fp8-" + Guid.NewGuid().ToString("N"));
    private readonly List<Tensor> _owned = [];

    public Qwen3Fp8SideModelTests()
    {
        // Load the settings file first: its first load would overwrite the overrides set below.
        _ = EngineKnobs.ModelsRoot.Value;
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
        KnobStore.Set(EngineKnobs.SideModelAutofetch, false);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.Flux2Qwen8bEncoder);
        KnobStore.Clear(EngineKnobs.SideModelAutofetch);
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        foreach (Tensor tensor in _owned) tensor.Dispose();
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void TheFp8SetIsTwoPinnedShardsAndTheirIndexInOneFolder()
    {
        SideModelSet set = SideModels.Qwen3_8B_Fp8;

        Assert.Equal(["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"],
            set.Files.Select(file => file.RepoPath));
        Assert.Equal(2, set.Weights.Count);
        Assert.All(set.Files, file =>
        {
            Assert.Equal("nvidia/Qwen3-8B-FP8", file.Repo);
            Assert.Equal("2cebc4c89e25abc17668c81b01dceaf3d8b914d5", file.Revision);
            Assert.Matches("^[0-9a-f]{64}$", file.Sha256);
            Assert.Equal(Path.Combine(_root, "text_encoders", "Qwen3-8B-FP8", file.RepoPath), Path.GetFullPath(ModelDownloader.TargetPath(file)));
        });
        Assert.Equal(SideModelSet.IndexRole, set.Files[2].Role);
    }

    [Fact]
    public void OpenVisionBanana9BListsTheFp8SetAndIrisZSmallKeepsTheFp4MixedFile()
    {
        IReadOnlyList<ModelAsset> ovb = ModelCatalog.Find("open-vision-banana-9b")!.Assets;
        IReadOnlyList<ModelAsset> iris = ModelCatalog.Find("iris-z-small")!.Assets;

        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, ovb));
        Assert.DoesNotContain(SideModels.Qwen3_8B_Fp4Mixed, ovb);
        Assert.Contains(SideModels.Qwen3_8B_Fp4Mixed, iris);
        Assert.DoesNotContain(iris, asset => asset.Repo == "nvidia/Qwen3-8B-FP8");
    }

    [Fact]
    public void MissingAssetsListsTheBuildTheSettingNames()
    {
        CatalogEntry ovb = ModelCatalog.Find("open-vision-banana-9b")!;

        IReadOnlyList<ModelAsset> unset = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp4mixed");
        IReadOnlyList<ModelAsset> optedIn = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8");
        IReadOnlyList<ModelAsset> named = ModelDownloader.MissingAssets(ovb);

        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, unset));
        Assert.DoesNotContain(SideModels.Qwen3_8B_Fp4Mixed, unset);
        Assert.Contains(SideModels.Qwen3_8B_Fp4Mixed, optedIn);
        Assert.DoesNotContain(optedIn, asset => asset.Repo == "nvidia/Qwen3-8B-FP8");
        Assert.Equal(unset, named);
        // Everything else the entry needs is still listed, once.
        Assert.Equal(unset.Count - SideModels.Qwen3_8B_Fp8.Files.Count + 1, optedIn.Count);
    }

    [Theory]
    [InlineData("klein-9b")]
    [InlineData("open-vision-banana-9b")]
    public void TheRecipeGivesTheNineBillionBuildsTheFp8EncoderUnlessTheSettingNamesTheOther(string variantId)
    {
        ResolvedModelVariant variant = Resolved(variantId);
        Flux2Config config = Flux2Variants.ConfigFor(variant);

        (LlamaStyleEncoderConfig encoder, SideModelSet files, SideModelChoice? choice) = Flux2Recipe.TextEncoderFor(config, variant);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "FP4Mixed");
        SideModelSet optedIn = Flux2Recipe.TextEncoderFor(config, variant).Files;

        Assert.Equal(4096, encoder.HiddenSize);
        Assert.Same(SideModels.Qwen3_8B, choice);
        Assert.Same(SideModels.Qwen3_8B_Fp8, files);
        Assert.Equal([SideModels.Qwen3_8B_Fp4Mixed], optedIn.Files);
    }

    [Theory]
    [InlineData("iris-z-small", "qwen_3_8b.safetensors")]
    [InlineData("klein-4b", "qwen_3_4b.safetensors")]
    [InlineData("open-vision-banana-4b", "qwen_3_4b.safetensors")]
    public void TheRecipeLeavesEveryOtherBuildItsOneEncoderFile(string variantId, string fileName)
    {
        ResolvedModelVariant variant = Resolved(variantId);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8");

        (_, SideModelSet files, SideModelChoice? choice) = Flux2Recipe.TextEncoderFor(Flux2Variants.ConfigFor(variant), variant);

        Assert.Null(choice);
        Assert.Equal(fileName, Assert.Single(files.Files).FileName);
    }

    [Fact]
    public async Task AnInstallHoldingOnlyTheFp4MixedFileKeepsUsingItAndFetchesNothing()
    {
        string old = Place(SideModels.Qwen3_8B_Fp4Mixed);
        ResolvedModelVariant variant = Resolved("open-vision-banana-9b");

        (SideModelSet used, IReadOnlyList<string> paths) =
            await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);

        Assert.True(SideModels.Qwen3_8B.OptInStandsIn);
        Assert.Same(SideModels.Qwen3_8B.OptIn, used);
        Assert.Equal([old], paths);
        Assert.Same(used, Flux2Recipe.TextEncoderFor(Flux2Variants.ConfigFor(variant), variant).Files);
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.False(File.Exists(ModelDownloader.TargetPath(file))));
    }

    /// <summary>What is offered for download is the build the load uses: an install with only the fp4-mixed file is offered no
    /// encoder at all (so the CLI does not ask), until the setting names the FP8 build.</summary>
    [Fact]
    public void AnInstallHoldingOnlyTheFp4MixedFileIsOfferedNoEncoderUntilTheFp8BuildIsNamed()
    {
        CatalogEntry ovb = ModelCatalog.Find("open-vision-banana-9b")!;
        Place(SideModels.Qwen3_8B_Fp4Mixed);

        IReadOnlyList<ModelAsset> unset = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8");
        IReadOnlyList<ModelAsset> named = ModelDownloader.MissingAssets(ovb);

        Assert.DoesNotContain(unset, asset => asset.Role == "text encoder" || asset.Repo == "nvidia/Qwen3-8B-FP8");
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, named));
    }

    /// <summary>The set's smallest file (the 82 KB shard index) fetched through the downloader: the pinned commit resolves and the
    /// bytes match the pinned SHA-256. Network=Real: excluded from the CPU lane; run with <c>--filter "Network=Real"</c>.</summary>
    [Fact]
    [Trait("Network", "Real")]
    public async Task TheShardIndexDownloadsAtThePinnedCommitAndMatchesItsHash()
    {
        ModelAsset index = SideModels.Qwen3_8B_Fp8.Files.Single(file => file.Role == SideModelSet.IndexRole);

        string path = await ModelDownloader.EnsureSideModelAsync(index, downloadIfMissing: true, onProgress: null, CancellationToken.None);

        Assert.Equal(index.Sha256, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant());
    }

    [Fact]
    public async Task ANewInstallAndAnInstallHoldingBothGetTheFp8Build()
    {
        // Nothing on disk: the FP8 build is what gets fetched, which this test's settings turn into the missing-file error.
        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None));
        Assert.Contains("nvidia/Qwen3-8B-FP8", missing.Message);

        Place(SideModels.Qwen3_8B_Fp4Mixed);
        string[] shards = [.. SideModels.Qwen3_8B_Fp8.Files.Select(Place)];
        (SideModelSet used, IReadOnlyList<string> paths) =
            await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);

        Assert.Same(SideModels.Qwen3_8B_Fp8, used);
        Assert.Equal(shards[..2], paths);
    }

    [Fact]
    public async Task NamingABuildOverridesWhatIsOnDisk()
    {
        string old = Place(SideModels.Qwen3_8B_Fp4Mixed);

        // fp8 named and only the fp4-mixed file present: the FP8 build is fetched, not stood in for.
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8");
        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None));
        Assert.Contains("nvidia/Qwen3-8B-FP8", missing.Message);

        // fp4mixed named with both present: the fp4-mixed file is used.
        foreach (ModelAsset file in SideModels.Qwen3_8B_Fp8.Files) Place(file);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp4mixed");
        (SideModelSet used, IReadOnlyList<string> paths) =
            await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);
        Assert.Same(SideModels.Qwen3_8B.OptIn, used);
        Assert.Equal([old], paths);
    }

    [Fact]
    public void AValueThatNamesNoBuildIsRefused()
    {
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "bf16");

        ArgumentException refusal = Assert.Throws<ArgumentException>(() => SideModels.Qwen3_8B.Named);

        Assert.Contains("numerics.flux2Qwen8bEncoder='bf16'", refusal.Message);
        Assert.Contains("'fp8' or 'fp4mixed'", refusal.Message);
    }

    /// <summary>A tiny Qwen3 in the release's layout, split so that a projection and its <c>weight_scale</c> sit in different shards.
    /// Loaded through the side-model set and one shard-set open, every FP8 projection carries its own scale and the mark that keeps it
    /// off the native fp8 GEMM, and the features equal those of the same weights decoded to float: the activation and KV-cache scales
    /// in the file (set to values that would show) take no part.</summary>
    [Fact]
    public async Task ATwoShardFp8FileLoadsAsOneCheckpointAndEncodesAsItsDecodedWeightsDo()
    {
        LlamaStyleEncoderConfig config = TinyQwen3;
        Dictionary<string, Tensor> dense = TinyWeights(config, seed: 21);
        SideModelSet set = SideModelSet.Sharded("test/tiny-qwen3-fp8", "0123abc", "text_encoders", "Tiny-Qwen3-FP8", "text encoder",
            ("model.safetensors.index.json", new string('0', 64)),
            ("model-00001-of-00002.safetensors", new string('1', 64)), ("model-00002-of-00002.safetensors", new string('2', 64)));
        Dictionary<string, float> scales = WriteModelOptShards(set, dense);

        IReadOnlyList<string> paths = await ModelDownloader.EnsureSideModelSetAsync(set, onProgress: null, CancellationToken.None);
        Assert.Equal(set.Weights.Select(ModelDownloader.TargetPath), paths);

        using CheckpointSource source = CheckpointSource.OpenShards(paths);
        using LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal));

        Tensor[] fp8 = encoder.EnumerateWeights().Where(weight => weight.DType.IsFp8).ToArray();
        Assert.Equal(config.NumLayers * 7, fp8.Length);
        Assert.All(fp8, weight => Assert.True(weight.SkipNativeFp8Gemm, $"an FP8 weight of shape {weight.Shape} is not marked"));
        Assert.All(scales, scale => Assert.Equal(scale.Value, source.Weights[scale.Key].Fp8ScaleFactor));

        // The reference: the same quantized weights, decoded to float before the encoder sees them.
        Dictionary<string, Tensor> decoded = new(dense, StringComparer.Ordinal);
        foreach (string key in scales.Keys)
        {
            Tensor wide = source.Weights[key].CastTo(DType.F32);
            _owned.Add(wide);
            decoded[key] = wide;
        }
        using LlamaStyleEncoder reference = new(config);
        reference.LoadWeights(decoded);

        using CpuBackend backend = new();
        int[] ids = [3, 17, 5, 29, 11, 2];
        int[] taps = [1, config.NumLayers];
        using Tensor got = encoder.EncodeMultiLayer(backend, [ids], taps);
        using Tensor want = reference.EncodeMultiLayer(backend, [ids], taps);

        ReadOnlySpan<float> g = got.AsReadOnlySpan<float>(), w = want.AsReadOnlySpan<float>();
        double difference = 0, norm = 0;
        for (int i = 0; i < w.Length; i++)
        {
            difference += ((double)g[i] - w[i]) * ((double)g[i] - w[i]);
            norm += (double)w[i] * w[i];
        }
        Assert.True(norm > 0);
        Assert.InRange(Math.Sqrt(difference / norm), 0.0, 1e-5);
    }

    private static LlamaStyleEncoderConfig TinyQwen3 => new()
    {
        HiddenSize = 16,
        NumLayers = 2,
        NumQueryHeads = 2,
        NumKvHeads = 1,
        HeadDim = 8,
        IntermediateSize = 32,
        VocabSize = 32,
        MaxPositionEmbeddings = 64,
        QkHeadNorm = true,
    };

    private static ResolvedModelVariant Resolved(string id) =>
        new("flux2", Flux2Variants.Catalog.Find(id)!, ModelVariantSource.Structure, "test");

    /// <summary>Writes a one-byte file where <paramref name="asset"/> belongs and returns its path.</summary>
    private static string Place(ModelAsset asset)
    {
        string path = ModelDownloader.TargetPath(asset);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, [0]);
        return path;
    }

    /// <summary>Random F32 weights under the keys of a Qwen3 causal-LM export.</summary>
    private Dictionary<string, Tensor> TinyWeights(LlamaStyleEncoderConfig config, int seed)
    {
        Random random = new(seed);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        void Add(string key, float offset, float spread, params long[] dims)
        {
            Tensor tensor = new(new TensorShape(dims), DType.F32);
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = offset + (float)(random.NextDouble() * 2 - 1) * spread;
            weights[key] = tensor;
            _owned.Add(tensor);
        }

        int h = config.HiddenSize;
        Add("model.embed_tokens.weight", 0f, 0.5f, config.VocabSize, h);
        Add("model.norm.weight", 1f, 0.2f, h);
        Add("lm_head.weight", 0f, 0.5f, config.VocabSize, h);
        for (int i = 0; i < config.NumLayers; i++)
        {
            string p = $"model.layers.{i}";
            Add($"{p}.input_layernorm.weight", 1f, 0.2f, h);
            Add($"{p}.post_attention_layernorm.weight", 1f, 0.2f, h);
            Add($"{p}.self_attn.q_norm.weight", 1f, 0.2f, config.HeadDim);
            Add($"{p}.self_attn.k_norm.weight", 1f, 0.2f, config.HeadDim);
            Add($"{p}.self_attn.q_proj.weight", 0f, 0.25f, config.QDim, h);
            Add($"{p}.self_attn.k_proj.weight", 0f, 0.25f, config.KvDim, h);
            Add($"{p}.self_attn.v_proj.weight", 0f, 0.25f, config.KvDim, h);
            Add($"{p}.self_attn.o_proj.weight", 0f, 0.25f, h, config.QDim);
            Add($"{p}.mlp.gate_proj.weight", 0f, 0.25f, config.IntermediateSize, h);
            Add($"{p}.mlp.up_proj.weight", 0f, 0.25f, config.IntermediateSize, h);
            Add($"{p}.mlp.down_proj.weight", 0f, 0.25f, h, config.IntermediateSize);
        }
        return weights;
    }

    /// <summary>Writes <paramref name="dense"/> as ModelOpt writes an FP8 model: every projection an E4M3 <c>weight</c> with scalar
    /// <c>weight_scale</c> and <c>input_scale</c> companions, <c>k_scale</c> and <c>v_scale</c> on the key and value projections, the
    /// rest as it is. Layer 0's weights go to the first shard and their weight scales to the second. Returns each projection's scale.</summary>
    private Dictionary<string, float> WriteModelOptShards(SideModelSet set, Dictionary<string, Tensor> dense)
    {
        Dictionary<string, Tensor> first = new(StringComparer.Ordinal), second = new(StringComparer.Ordinal);
        Dictionary<string, float> scales = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in dense)
        {
            bool layerZero = key.StartsWith("model.layers.0.", StringComparison.Ordinal);
            if (!key.Contains("_proj.", StringComparison.Ordinal))
            {
                (layerZero ? first : second)[key] = tensor;
                continue;
            }
            Tensor packed = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(tensor);
            _owned.Add(packed);
            scales[key] = packed.Fp8ScaleFactor;
            string prefix = key[..^".weight".Length];
            (layerZero ? first : second)[key] = packed;
            second[prefix + ".weight_scale"] = Scalar(packed.Fp8ScaleFactor);
            (layerZero ? first : second)[prefix + ".input_scale"] = Scalar(13f);
            if (prefix.EndsWith(".k_proj", StringComparison.Ordinal)) second[prefix + ".k_scale"] = Scalar(5f);
            if (prefix.EndsWith(".v_proj", StringComparison.Ordinal)) second[prefix + ".v_scale"] = Scalar(5f);
            // The file holds the raw E4M3 values; the scale is only in the companion.
            packed.Fp8ScaleFactor = 1f;
        }

        string[] paths = [.. set.Files.Select(ModelDownloader.TargetPath)];
        Directory.CreateDirectory(Path.GetDirectoryName(paths[0])!);
        SafeTensorsWriter.Save(paths[0], first);
        SafeTensorsWriter.Save(paths[1], second);
        IEnumerable<string> entries = first.Keys.Select(key => $"\"{key}\":\"{Path.GetFileName(paths[0])}\"")
            .Concat(second.Keys.Select(key => $"\"{key}\":\"{Path.GetFileName(paths[1])}\""));
        File.WriteAllText(paths[2], "{\"weight_map\":{" + string.Join(",", entries) + "}}");
        return scales;
    }

    private Tensor Scalar(float value)
    {
        Tensor tensor = new(new TensorShape([]), DType.F32);
        tensor.AsSpan<float>()[0] = value;
        _owned.Add(tensor);
        return tensor;
    }
}
