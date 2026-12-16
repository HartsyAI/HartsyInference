using System.Net;
using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.HuggingFace;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The Qwen3-8B text encoder builds of FLUX.2 Klein 9B and Open Vision Banana 9B as side models: what the catalog and the
/// recipe name, which build an install ends up with and what it is told, and a two-shard file in the release's layout loading
/// as one checkpoint. The models root is a temp folder and side-model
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
    public void TheFp8SetIsTwoShardsPinnedByCommitAndHashInOneFolder()
    {
        SideModelSet set = SideModels.Qwen3_8B_Fp8;

        Assert.Equal(["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], set.Files.Select(file => file.RepoPath));
        Assert.All(set.Files, file =>
        {
            Assert.Equal("nvidia/Qwen3-8B-FP8", file.Repo);
            Assert.Equal("2cebc4c89e25abc17668c81b01dceaf3d8b914d5", file.Revision);
            Assert.Matches("^[0-9a-f]{64}$", file.Sha256);
            Assert.Equal(Path.Combine(_root, "text_encoders", "Qwen3-8B-FP8", file.RepoPath), Path.GetFullPath(ModelDownloader.TargetPath(file)));
        });
    }

    /// <summary>The <c>fp8-l6bf16</c> build is the FP8 build's own two files with one more after them: three tensors cut out of
    /// <c>Qwen/Qwen3-8B</c> at a pinned commit, under a pinned hash. The cut-out file has a folder of its own, so a load of
    /// the FP8 shards' folder (every safetensors file in it, in name order) cannot take it in and be the other build.</summary>
    [Fact]
    public void TheLayerSixBuildIsTheFp8ShardsPlusThreePinnedBf16TensorsLoadedLast()
    {
        ModelAsset extra = SideModels.Qwen3_8B_Layer6MlpBf16;
        ModelAsset[] files = [.. SideModels.Qwen3_8B_Fp8.Files, extra];

        Assert.Equal(files, SideModels.Qwen3_8B_Fp8Layer6Bf16.Files);
        Assert.Equal(("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"), (extra.Repo, extra.Revision));
        Assert.Equal(
            ["model.layers.6.mlp.gate_proj.weight", "model.layers.6.mlp.up_proj.weight", "model.layers.6.mlp.down_proj.weight"], extra.Tensors);
        Assert.Matches("^[0-9a-f]{64}$", extra.Sha256);
        Assert.Equal(Path.Combine(_root, "text_encoders", "Qwen3-8B-Layer6-MLP-BF16", "qwen3-8b-layer6-mlp-bf16.safetensors"),
            Path.GetFullPath(ModelDownloader.TargetPath(extra)));
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, shard => Assert.NotEqual(
            Path.GetDirectoryName(ModelDownloader.TargetPath(extra)), Path.GetDirectoryName(ModelDownloader.TargetPath(shard))));
    }

    [Fact]
    public void TheSettingListsExactlyTheBuildsAndBindsWhenTheModelLoads()
    {
        Knob<string?> setting = EngineKnobs.Flux2Qwen8bEncoder;

        Assert.Equal(["fp8", "fp8-l6bf16", "fp4mixed"], SideModels.Qwen3_8B.Builds.Select(build => build.Value));
        Assert.Equal(SideModels.Qwen3_8B.Builds.Select(build => build.Value), setting.Choices);
        Assert.Equal("fp8", SideModels.Qwen3_8B.Default.Value);
        Assert.Equal("fp4mixed", SideModels.Qwen3_8B.Legacy!.Value);
        Assert.Equal(KnobScope.Construction, setting.Scope);
    }

    /// <summary>The encoder is chosen when a pipeline is built and built pipelines are cached without it in their key, so a
    /// request that asked for another build would be served by whichever pipeline is cached. Such a request is refused instead.</summary>
    [Fact]
    public void ARequestCannotNameABuild()
    {
        RequestSettings request = new() { Set = new Dictionary<string, string> { ["numerics.flux2Qwen8bEncoder"] = "fp4mixed" } };

        ArgumentException refusal = Assert.Throws<ArgumentException>(() => request.Resolve());

        Assert.Contains("numerics.flux2Qwen8bEncoder", refusal.Message);
        Assert.Contains("cannot be changed per request", refusal.Message);
    }

    /// <summary>A value that names no build is refused where it is set (the settings file, <c>--set</c>, a host), not at the first
    /// load or listing that reads it.</summary>
    [Fact]
    public void AValueThatNamesNoBuildIsRefusedWhereItIsSet()
    {
        ArgumentException host = Assert.Throws<ArgumentException>(() => KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "bf16"));
        bool accepted = KnobProfiles.Default.TrySet("numerics.flux2Qwen8bEncoder", "bf16", out _, out string? error);
        InvalidOperationException file = Assert.Throws<InvalidOperationException>(() => KnobFile.Save("numerics.flux2Qwen8bEncoder", "bf16"));

        Assert.Contains("takes one of 'fp8', 'fp8-l6bf16', 'fp4mixed', or no value; got 'bf16'", host.Message);
        Assert.False(accepted);
        Assert.Contains("got 'bf16'", error);
        Assert.Contains("got 'bf16'", file.Message);
        Assert.Null(SideModels.Qwen3_8B.Named);
        // Case and surrounding space are not what is refused.
        Assert.True(KnobProfiles.Default.TrySet("numerics.flux2Qwen8bEncoder", " FP8-L6BF16 ", out _, out _));
    }

    [Fact]
    public void OpenVisionBanana9BListsTheFp8SetAndIrisZSmallKeepsTheFp4MixedFile()
    {
        IReadOnlyList<ModelAsset> ovb = ModelCatalog.Find("open-vision-banana-9b")!.Assets;
        IReadOnlyList<ModelAsset> iris = ModelCatalog.Find("iris-z-small")!.Assets;

        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, ovb));
        Assert.DoesNotContain(SideModels.Qwen3_8B_Fp4Mixed, ovb);
        Assert.DoesNotContain(SideModels.Qwen3_8B_Layer6MlpBf16, ovb);
        Assert.Contains(SideModels.Qwen3_8B_Fp4Mixed, iris);
        Assert.DoesNotContain(iris, asset => asset.Repo == "nvidia/Qwen3-8B-FP8");
    }

    [Fact]
    public void MissingAssetsListsTheBuildTheSettingNames()
    {
        CatalogEntry ovb = ModelCatalog.Find("open-vision-banana-9b")!;

        IReadOnlyList<ModelAsset> unset = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp4mixed");
        IReadOnlyList<ModelAsset> legacy = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8-l6bf16");
        IReadOnlyList<ModelAsset> layerSix = ModelDownloader.MissingAssets(ovb);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8");
        IReadOnlyList<ModelAsset> named = ModelDownloader.MissingAssets(ovb);

        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, unset));
        Assert.DoesNotContain(SideModels.Qwen3_8B_Fp4Mixed, unset);
        Assert.Contains(SideModels.Qwen3_8B_Fp4Mixed, legacy);
        Assert.DoesNotContain(legacy, asset => asset.Repo == "nvidia/Qwen3-8B-FP8");
        Assert.Equal(unset, named);
        // Everything else the entry needs is still listed, once.
        Assert.Equal(unset.Count - 1, legacy.Count);
        Assert.Equal(unset.Count + 1, layerSix.Count);
        Assert.All(SideModels.Qwen3_8B_Fp8Layer6Bf16.Files, file => Assert.Contains(file, layerSix));
    }

    [Theory]
    [InlineData("klein-9b")]
    [InlineData("klein-base-9b")]
    [InlineData("open-vision-banana-9b")]
    public void TheRecipeGivesTheNineBillionBuildsTheFp8EncoderUnlessTheSettingNamesAnother(string variantId)
    {
        ResolvedModelVariant variant = Resolved(variantId);
        Flux2Config config = Flux2Variants.ConfigFor(variant);

        (LlamaStyleEncoderConfig encoder, SideModelSet files, SideModelChoice? choice) = Flux2Recipe.TextEncoderFor(config, variant);
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "FP4Mixed");
        SideModelSet legacy = Flux2Recipe.TextEncoderFor(config, variant).Files;
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8-l6bf16");
        SideModelSet layerSix = Flux2Recipe.TextEncoderFor(config, variant).Files;

        Assert.Equal(4096, encoder.HiddenSize);
        Assert.Same(SideModels.Qwen3_8B, choice);
        Assert.Same(SideModels.Qwen3_8B_Fp8, files);
        Assert.Equal([SideModels.Qwen3_8B_Fp4Mixed], legacy.Files);
        Assert.Same(SideModels.Qwen3_8B_Fp8Layer6Bf16, layerSix);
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

    /// <summary>The stand-in: nothing is fetched, the load says which build it used and why in one warning, and that line names
    /// both settings that end it.</summary>
    [Fact]
    public async Task AnInstallHoldingOnlyTheFp4MixedFileKeepsUsingItAndSaysSoOnce()
    {
        string old = Place(SideModels.Qwen3_8B_Fp4Mixed);
        ResolvedModelVariant variant = Resolved("open-vision-banana-9b");

        SideModelSelection used = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);

        Assert.Equal(("fp4mixed", SideModelPick.LegacyOnDisk), (used.Build.Value, used.Why));
        Assert.Equal([old], used.Paths);
        Assert.Equal("fp4mixed (on disk, default absent)", used.Describe());
        Assert.Equal(
            $"[SideModel] Qwen3-8B text encoder: build 'fp4mixed' ({old}). It is on disk and the default build 'fp8' is not, so it is "
            + "used and nothing is fetched. Its NVFP4 projections are less precise than FP8 ones, and the prompt features move with them. "
            + "numerics.flux2Qwen8bEncoder=fp8 fetches and uses the default; numerics.flux2Qwen8bEncoder=fp4mixed keeps this build and "
            + "ends this warning.", used.Notice);
        Assert.Same(used.Build.Set, Flux2Recipe.TextEncoderFor(Flux2Variants.ConfigFor(variant), variant).Files);
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.False(File.Exists(ModelDownloader.TargetPath(file))));
    }

    /// <summary>One load writes one line about the build: a single warning for a stand-in, a single information line for the
    /// default, each the text the load returns. The log sink is process-wide; this collection runs apart from every other, so
    /// installing one here cannot take lines from another test.</summary>
    [Fact]
    public async Task EachLoadLogsItsBuildOnce()
    {
        List<(LogLevel Level, string Message)> lines = [];
        Logs.SetLogger((level, message) =>
        {
            if (message.StartsWith("[SideModel]", StringComparison.Ordinal))
            {
                lock (lines) lines.Add((level, message));
            }
        });
        try
        {
            Place(SideModels.Qwen3_8B_Fp4Mixed);
            SideModelSelection standIn = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);
            Assert.Equal([(LogLevel.Warning, standIn.Notice)], lines);

            lines.Clear();
            foreach (ModelAsset file in SideModels.Qwen3_8B_Fp8.Files) Place(file);
            SideModelSelection byDefault = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);
            Assert.Equal([(LogLevel.Info, byDefault.Notice)], lines);
            Assert.Contains("The older build 'fp4mixed' on disk is not used.", byDefault.Notice);
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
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

        Assert.DoesNotContain(unset, asset => asset.Role == "text encoder");
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, named));
    }

    /// <summary>The two shards are the whole FP8 build: placed by hand with no index beside them, they are the build in use.
    /// Once they are there the older file is no longer used, and the load's one line says so.</summary>
    [Fact]
    public async Task ANewInstallAndAnInstallHoldingBothGetTheFp8Build()
    {
        // Nothing on disk: the FP8 build is what gets fetched, which this test's settings turn into the missing-file error.
        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None));
        Assert.Contains("nvidia/Qwen3-8B-FP8", missing.Message);

        Place(SideModels.Qwen3_8B_Fp4Mixed);
        string[] shards = [.. SideModels.Qwen3_8B_Fp8.Files.Select(Place)];
        SideModelSelection used = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);

        Assert.Equal(("fp8", SideModelPick.Default), (used.Build.Value, used.Why));
        Assert.Equal(shards, used.Paths);
        Assert.Equal("fp8 (default)", used.Describe());
        Assert.Equal("[SideModel] Qwen3-8B text encoder: build 'fp8', the default (numerics.flux2Qwen8bEncoder is unset). "
            + "The older build 'fp4mixed' on disk is not used.", used.Notice);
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
        SideModelSelection used = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);
        Assert.Equal(("fp4mixed", SideModelPick.Named), (used.Build.Value, used.Why));
        Assert.Equal([old], used.Paths);
        Assert.Equal("[SideModel] Qwen3-8B text encoder: build 'fp4mixed', named by numerics.flux2Qwen8bEncoder.", used.Notice);
    }

    [Fact]
    public async Task NamingTheLayerSixBuildOffersItsFilesAndLoadsThemInOrder()
    {
        CatalogEntry ovb = ModelCatalog.Find("open-vision-banana-9b")!;
        KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, "fp8-l6bf16");

        // Nothing on disk: all three files are offered. With the FP8 build already there, only the three tensors are.
        IReadOnlyList<ModelAsset> fresh = ModelDownloader.MissingAssets(ovb);
        string[] shards = [.. SideModels.Qwen3_8B_Fp8.Files.Select(Place)];
        IReadOnlyList<ModelAsset> afterFp8 = ModelDownloader.MissingAssets(ovb);
        Assert.All(SideModels.Qwen3_8B_Fp8Layer6Bf16.Files, file => Assert.Contains(file, fresh));
        Assert.Equal([SideModels.Qwen3_8B_Layer6MlpBf16], afterFp8.Where(asset => asset.TargetSubdir == "text_encoders"));

        string extra = Place(SideModels.Qwen3_8B_Layer6MlpBf16);
        SideModelSelection used = await ModelDownloader.EnsureSideModelSetAsync(SideModels.Qwen3_8B, onProgress: null, CancellationToken.None);

        Assert.Equal(("fp8-l6bf16", SideModelPick.Named), (used.Build.Value, used.Why));
        Assert.Equal([shards[0], shards[1], extra], used.Paths);
        // Unset, the same disk is the plain FP8 build: the extra file is not picked up by its presence.
        KnobStore.Clear(EngineKnobs.Flux2Qwen8bEncoder);
        Assert.Same(SideModels.Qwen3_8B_Fp8, SideModels.Qwen3_8B.Selected.Set);
    }

    /// <summary>A result records the build it was made with and why, so two outputs from different encoders can be told apart;
    /// a variant whose encoder has one build records nothing.</summary>
    [Fact]
    public void AResultRecordsTheEncoderBuildItWasMadeWith()
    {
        Dictionary<string, string> recorded = Flux2Recipe.WithTextEncoderBuild("fp8-l6bf16 (named)", new() { ["arch"] = "flux2" });
        Dictionary<string, string> single = Flux2Recipe.WithTextEncoderBuild(null, new() { ["arch"] = "flux2" });

        Assert.Equal("fp8-l6bf16 (named)", recorded["text_encoder_build"]);
        Assert.DoesNotContain("text_encoder_build", single.Keys);
    }

    /// <summary>The memory plan sizes the encoder build the load will use, read the way it loads: the three builds hold different
    /// amounts, a tensor the last file holds replaces the shard's, and a language model's <c>lm_head</c> is not counted.</summary>
    [Fact]
    public void TheMemoryPlanCountsTheBuildInUse()
    {
        ResolvedModelVariant variant = Resolved("open-vision-banana-9b");
        const string mlp = "model.layers.6.mlp.gate_proj.weight";
        string[] shards = [.. SideModels.Qwen3_8B_Fp8.Files.Select(ModelDownloader.TargetPath)];
        Directory.CreateDirectory(Path.GetDirectoryName(shards[0])!);
        // FP8 shards: a 128-byte fp8 projection and a 64-byte bf16 norm, then a 256-byte lm_head that no encoder loads.
        SaveTensors(shards[0], (mlp, DType.F8E4M3, [8, 16]), ("model.norm.weight", DType.BF16, [32]));
        SaveTensors(shards[1], ("lm_head.weight", DType.BF16, [8, 16]));
        // The cut-out file: the same projection in bf16, 256 bytes. The fp4-mixed file: one 512-byte tensor.
        SaveTensors(ModelDownloader.TargetPath(SideModels.Qwen3_8B_Layer6MlpBf16), (mlp, DType.BF16, [8, 16]));
        SaveTensors(ModelDownloader.TargetPath(SideModels.Qwen3_8B_Fp4Mixed), ("model.norm.weight", DType.F32, [128]));
        CheckpointHeader header = CheckpointHeader.Read(shards[0]);
        Flux2Recipe recipe = new();

        long Planned(string? value)
        {
            if (value is null) KnobStore.Clear(EngineKnobs.Flux2Qwen8bEncoder);
            else KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, value);
            SideModelSet set = recipe.DescribeMemoryFor(variant, header)!.TextEncoder!;
            Assert.Same(SideModels.Qwen3_8B.Selected.Set, set);
            return CheckpointMemoryProfile.SideInventory(set, MemoryComponent.TextEncoder)!
                .ResidentBytes(MemoryComponent.TextEncoder, _ => true);
        }

        Assert.Equal(128 + 64, Planned(null));
        Assert.Equal(128 + 64, Planned("fp8"));
        Assert.Equal(256 + 64, Planned("fp8-l6bf16"));
        Assert.Equal(512, Planned("fp4mixed"));
        // A build that is not all on disk is not guessed at.
        File.Delete(shards[1]);
        Assert.Null(CheckpointMemoryProfile.SideInventory(SideModels.Qwen3_8B_Fp8, MemoryComponent.TextEncoder));
    }

    /// <summary>The host memory plan of Open Vision Banana 9B holds the encoder build the setting selects, as its loader holds it:
    /// the FP8 builds keep every projection a file view and copy only the token embedding to F32; the fp4-mixed file also unpacks
    /// its NVFP4 groups to fp8 copies. One spec, the setting flipped between calls: the cached profile follows it.</summary>
    [Fact]
    public void TheHostMemoryPlanHoldsTheEncoderBuildTheSettingSelects()
    {
        const string embedding = "model.embed_tokens.weight", mlp = "model.layers.6.mlp.gate_proj.weight";
        string[] shards = [.. SideModels.Qwen3_8B_Fp8.Files.Select(ModelDownloader.TargetPath)];
        // FP8 shards: a 1024-byte bf16 embedding, two 128-byte fp8 projections with a 4-byte scale, a 32-byte norm; a 2048-byte lm_head.
        SaveTensors(shards[0], (embedding, DType.BF16, [32, 16]), ("model.layers.0.self_attn.q_proj.weight", DType.F8E4M3, [8, 16]),
            ("model.layers.0.self_attn.q_proj.weight_scale", DType.F32, [1]), (mlp, DType.F8E4M3, [8, 16]), ("model.norm.weight", DType.BF16, [16]));
        SaveTensors(shards[1], ("lm_head.weight", DType.BF16, [64, 16]));
        // The cut-out file: layer 6's projection in bf16, 256 bytes in place of the shard's 128.
        SaveTensors(ModelDownloader.TargetPath(SideModels.Qwen3_8B_Layer6MlpBf16), (mlp, DType.BF16, [8, 16]));
        // The fp4-mixed file: the embedding and one 64-byte NVFP4 group with its 8-byte block scale.
        SaveTensors(ModelDownloader.TargetPath(SideModels.Qwen3_8B_Fp4Mixed), (embedding, DType.BF16, [32, 16]),
            ("model.layers.0.mlp.up_proj.weight", DType.U8, [8, 8]), ("model.layers.0.mlp.up_proj.weight_scale", DType.F8E4M3, [8, 1]));
        string transformer = Path.Combine(_root, "diffusion_models", "ovb-9b.safetensors");
        SaveTensors(transformer, ("x_embedder.weight", DType.F32, [8, 8]), ("transformer_blocks.0.attn.to_q.weight", DType.F32, [8, 8]),
            ("single_transformer_blocks.0.attn.to_out.weight", DType.F32, [8, 8]));
        ModelSpec spec = new() { Requested = "flux2:open-vision-banana-9b", Modality = Modality.Image, LocalPath = transformer };
        const long embeddingF32 = 32 * 16 * 4;

        HostMemoryPart Encoder(string? value)
        {
            if (value is null) KnobStore.Clear(EngineKnobs.Flux2Qwen8bEncoder);
            else KnobStore.Set(EngineKnobs.Flux2Qwen8bEncoder, value);
            return CheckpointMemoryProfile.For(spec).HostEstimate(streamed: false).Parts.Single(part => part.Name == "text encoder");
        }

        HostMemoryPart fp8 = Encoder(null);
        Assert.Equal(embeddingF32, fp8.OwnedBytes);
        Assert.Equal(1024 + 128 + 4 + 128 + 32, fp8.MappedBytes);
        Assert.True(fp8.Firm);
        HostMemoryPart layerSix = Encoder("fp8-l6bf16");
        Assert.Equal(embeddingF32, layerSix.OwnedBytes);
        Assert.Equal(1024 + 128 + 4 + 256 + 32, layerSix.MappedBytes);
        HostMemoryPart fp4Mixed = Encoder("fp4mixed");
        Assert.Equal(embeddingF32 + 2 * 64, fp4Mixed.OwnedBytes);
        Assert.Equal(1024 + 8, fp4Mixed.MappedBytes);
        Assert.Equal(fp8, Encoder("fp8"));
    }

    /// <summary>A setting value that names no build must not break the memory profile of a model that does not use the encoder, and
    /// the host check of one that does is skipped rather than thrown.</summary>
    [Fact]
    public void ABadEncoderSettingLeavesOtherMemoryProfilesAndSkipsTheHostCheck()
    {
        string transformer = Path.Combine(_root, "diffusion_models", "bad-setting.safetensors");
        SaveTensors(transformer, ("x_embedder.weight", DType.F32, [8, 8]), ("transformer_blocks.0.attn.to_q.weight", DType.F32, [8, 8]));
        ModelSpec fourB = new() { Requested = "flux2:open-vision-banana-4b", Modality = Modality.Image, LocalPath = transformer };
        ModelSpec nineB = fourB with { Requested = "flux2:open-vision-banana-9b" };
        // As a settings file stores a value: unchecked, which KnobStore.Set would refuse.
        typeof(KnobStore).GetMethod("SetByIdRaw", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!
            .Invoke(null, [EngineKnobs.Flux2Qwen8bEncoder.Id, "no-such-build", "test"]);
        Assert.Throws<ArgumentException>(() => SideModels.Qwen3_8B.Selected);

        Assert.NotNull(CheckpointMemoryProfile.For(fourB).HostEstimate(streamed: false));
        HostMemoryDevice device = new(true, 1L << 20, _ => true, Core.Memory.Vram.VramPolicy.For(Core.Memory.Vram.VramTier.Auto), false);
        Assert.Null(HostMemoryPreflight.Check(nineB, device, new HostMemoryReading(1L << 32, 1L << 32, null), refusalOn: true));
    }

    /// <summary>The shard download with a stand-in for Hugging Face: each file is asked for at the set's pinned commit, lands
    /// under its own name, and a shard whose bytes miss its hash is discarded while the one before it stays.</summary>
    [Fact]
    public async Task EachShardIsFetchedAtThePinnedCommitAndCheckedAgainstItsOwnHash()
    {
        byte[] first = [1, 2, 3, 4], second = [5, 6, 7];
        SideModelSet set = SideModelSet.Sharded("acme/encoder-fp8", "0123abc", "text_encoders", "Acme-FP8", "text encoder",
            ("model-00001-of-00002.safetensors", Sha(first)), ("model-00002-of-00002.safetensors", Sha(second)));
        StandInHub hub = new(new Dictionary<string, byte[]>
        {
            ["https://huggingface.co/acme/encoder-fp8/resolve/0123abc/model-00001-of-00002.safetensors"] = first,
            ["https://huggingface.co/acme/encoder-fp8/resolve/0123abc/model-00002-of-00002.safetensors"] = second,
        });
        using HuggingFaceClient client = new(null, new HttpClient(hub));

        IReadOnlyList<string> paths = await ModelDownloader.EnsureSideModelSetAsync(client, set, allowDownload: true, null, CancellationToken.None);

        Assert.Equal(2, hub.Requests.Count);
        Assert.Equal(first, File.ReadAllBytes(paths[0]));
        Assert.Equal(second, File.ReadAllBytes(paths[1]));
        Assert.Equal(Path.Combine(_root, "text_encoders", "Acme-FP8", "model-00002-of-00002.safetensors"), Path.GetFullPath(paths[1]));

        // A second set whose second shard is pinned to other bytes: the first shard lands, the second is refused and leaves nothing.
        SideModelSet corrupt = SideModelSet.Sharded("acme/encoder-fp8", "0123abc", "text_encoders", "Acme-FP8-bad", "text encoder",
            ("model-00001-of-00002.safetensors", Sha(first)), ("model-00002-of-00002.safetensors", Sha([9, 9, 9])));
        InvalidOperationException mismatch = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            ModelDownloader.EnsureSideModelSetAsync(client, corrupt, allowDownload: true, null, CancellationToken.None));
        Assert.Contains("SHA-256 mismatch", mismatch.Message);
        Assert.Contains("model-00002-of-00002.safetensors", mismatch.Message);
        Assert.True(File.Exists(ModelDownloader.TargetPath(corrupt.Files[0])));
        Assert.False(File.Exists(ModelDownloader.TargetPath(corrupt.Files[1])));
        Assert.False(File.Exists(ModelDownloader.TargetPath(corrupt.Files[1]) + ".tmp"));
    }

    /// <summary>The real FP8 set against the stand-in: both requests carry NVIDIA's pinned commit, and bytes that are not the
    /// pinned shard are refused.</summary>
    [Fact]
    public async Task TheFp8SetAsksForNvidiasPinnedCommitAndRefusesOtherBytes()
    {
        StandInHub hub = new(new Dictionary<string, byte[]>
        {
            ["https://huggingface.co/nvidia/Qwen3-8B-FP8/resolve/2cebc4c89e25abc17668c81b01dceaf3d8b914d5/model-00001-of-00002.safetensors"] = [0],
        });
        using HuggingFaceClient client = new(null, new HttpClient(hub));

        InvalidOperationException mismatch = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            ModelDownloader.EnsureSideModelSetAsync(client, SideModels.Qwen3_8B_Fp8, allowDownload: true, null, CancellationToken.None));

        Assert.Contains("expected 03c026459da42bd970a6c4de97a14eb11f1d43919385d3e6fed4f184d4fc01af", mismatch.Message);
        Assert.Single(hub.Requests);
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.False(File.Exists(ModelDownloader.TargetPath(file))));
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
            ("model-00001-of-00002.safetensors", new string('1', 64)), ("model-00002-of-00002.safetensors", new string('2', 64)));
        Dictionary<string, float> scales = WriteModelOptShards(set, dense);

        IReadOnlyList<string> paths = await ModelDownloader.EnsureSideModelSetAsync(set, onProgress: null, CancellationToken.None);
        Assert.Equal(set.Files.Select(ModelDownloader.TargetPath), paths);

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

        Assert.InRange(RelativeDifference(got, want), 0.0, 1e-5);
    }

    /// <summary>The same tiny file with a third weight file loaded over it, as <c>fp8-l6bf16</c> is built: layer 0's three MLP
    /// projections in bf16. Those three reach the encoder in bf16 (the FP8 ones and their scales are gone), every other projection
    /// stays FP8, and the features are those of the bf16 values there and the decoded FP8 weights everywhere else.</summary>
    [Fact]
    public async Task AWeightFileLoadedAfterTheShardsReplacesTheTensorsItNames()
    {
        LlamaStyleEncoderConfig config = TinyQwen3;
        Dictionary<string, Tensor> dense = TinyWeights(config, seed: 22);
        SideModelSet shards = SideModelSet.Sharded("test/tiny-qwen3-fp8", "0123abc", "text_encoders", "Tiny-Qwen3-L0", "text encoder",
            ("model-00001-of-00002.safetensors", new string('1', 64)), ("model-00002-of-00002.safetensors", new string('2', 64)));
        string[] replaced = [.. new[] { "gate", "up", "down" }.Select(name => $"model.layers.0.mlp.{name}_proj.weight")];
        ModelAsset extra = new()
        {
            Repo = "test/tiny-qwen3", RepoPath = "model-00001-of-00005.safetensors", Revision = "0123abc", Tensors = replaced,
            TargetSubdir = "text_encoders", TargetName = "Tiny-Qwen3-L0/layer0-mlp-bf16.safetensors", Role = "text encoder",
            Sha256 = new string('3', 64),
        };
        SideModelSet set = shards.WithOverride(extra);
        Dictionary<string, float> scales = WriteModelOptShards(shards, dense);
        Dictionary<string, Tensor> bf16 = new(StringComparer.Ordinal);
        foreach (string key in replaced)
        {
            Tensor narrow = dense[key].CastTo(DType.BF16);
            _owned.Add(narrow);
            bf16[key] = narrow;
        }
        SafeTensorsWriter.Save(ModelDownloader.TargetPath(extra), bf16);

        IReadOnlyList<string> paths = await ModelDownloader.EnsureSideModelSetAsync(set, onProgress: null, CancellationToken.None);
        Assert.Equal(3, paths.Count);
        Assert.Equal(ModelDownloader.TargetPath(extra), paths[2]);

        using CheckpointSource source = CheckpointSource.OpenShards(paths);
        using LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal));

        Assert.All(replaced, key => Assert.Equal(DType.BF16, source.Weights[key].DType));
        Assert.Equal(config.NumLayers * 7 - 3, encoder.EnumerateWeights().Count(weight => weight.DType.IsFp8));
        Assert.DoesNotContain(source.Weights.Keys, key => key.EndsWith(".weight_scale", StringComparison.Ordinal));

        Dictionary<string, Tensor> expected = new(dense, StringComparer.Ordinal);
        foreach (string key in scales.Keys)
        {
            Tensor wide = source.Weights[key].CastTo(DType.F32);
            _owned.Add(wide);
            expected[key] = wide;
        }
        using LlamaStyleEncoder reference = new(config);
        reference.LoadWeights(expected);

        using CpuBackend backend = new();
        int[] ids = [3, 17, 5, 29, 11, 2];
        int[] taps = [1, config.NumLayers];
        using Tensor got = encoder.EncodeMultiLayer(backend, [ids], taps);
        using Tensor want = reference.EncodeMultiLayer(backend, [ids], taps);
        Assert.InRange(RelativeDifference(got, want), 0.0, 1e-5);

        // The control: without the third file the same encode differs, so the replacement is what was measured.
        using CheckpointSource plain = CheckpointSource.OpenShards(paths.Take(2).ToArray());
        using LlamaStyleEncoder unreplaced = new(config);
        unreplaced.LoadWeights(new Dictionary<string, Tensor>(plain.Weights, StringComparer.Ordinal));
        using Tensor other = unreplaced.EncodeMultiLayer(backend, [ids], taps);
        Assert.True(RelativeDifference(other, want) > 1e-3);
    }

    private static double RelativeDifference(Tensor got, Tensor want)
    {
        ReadOnlySpan<float> g = got.AsReadOnlySpan<float>(), w = want.AsReadOnlySpan<float>();
        double difference = 0, norm = 0;
        for (int i = 0; i < w.Length; i++)
        {
            difference += ((double)g[i] - w[i]) * ((double)g[i] - w[i]);
            norm += (double)w[i] * w[i];
        }
        Assert.True(norm > 0);
        return Math.Sqrt(difference / norm);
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
        return scales;
    }

    /// <summary>Writes a safetensors file of zero-filled tensors with the given names, dtypes and shapes.</summary>
    private void SaveTensors(string path, params (string Name, DType DType, long[] Shape)[] tensors)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        foreach ((string name, DType dtype, long[] shape) in tensors)
        {
            Tensor tensor = new(new TensorShape(shape), dtype);
            _owned.Add(tensor);
            file[name] = tensor;
        }
        SafeTensorsWriter.Save(path, file);
    }

    private static string Sha(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    /// <summary>Hugging Face as a table of URL to bytes; any other URL is a 404. Remembers what was asked.</summary>
    private sealed class StandInHub(IReadOnlyDictionary<string, byte[]> files) : HttpMessageHandler
    {
        public List<string> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string url = request.RequestUri!.AbsoluteUri;
            Requests.Add(url);
            return Task.FromResult(files.TryGetValue(url, out byte[]? body)
                ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) }
                : new HttpResponseMessage(HttpStatusCode.NotFound) { Content = new StringContent("not found: " + url) });
        }
    }

    private Tensor Scalar(float value)
    {
        Tensor tensor = new(new TensorShape([]), DType.F32);
        tensor.AsSpan<float>()[0] = value;
        _owned.Add(tensor);
        return tensor;
    }
}
