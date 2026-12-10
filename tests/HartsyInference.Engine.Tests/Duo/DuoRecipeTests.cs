using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Duo recipe on the CPU with a synthetic release: construction from the release folder, the output mapping, and the refusals.
/// The codecs are fakes and nothing here uses released weights.</summary>
public sealed class DuoRecipeTests(ITestOutputHelper output) : IDisposable
{
    private readonly DuoReleaseFixture _release = new();
    private readonly ITestOutputHelper _output = output;
    private readonly CpuBackend _backend = new();

    public void Dispose()
    {
        _release.Dispose();
        _backend.Dispose();
    }

    [Fact]
    public void EachReleaseResolvesToItsStageWithItsOwnSamplerDefaults()
    {
        foreach (string causal in new[] { "duo-v1-causal", "duo-v1-2-causal" })
        {
            VideoDefaults defaults = Assert.IsType<DuoRecipe>(VideoRecipeRegistry.Resolve(causal)).Defaults;
            Assert.Equal((50, 1f), (defaults.Steps, defaults.FlowShift!.Value));
        }
        VideoDefaults distilled = Assert.IsType<DuoRecipe>(VideoRecipeRegistry.Resolve("duo-v1-distill")).Defaults;
        Assert.Equal((4, 5f), (distilled.Steps, distilled.FlowShift!.Value));
    }

    [Fact]
    public async Task ADistilledReleaseGeneratesFromARunFolderWithReNoise()
    {
        using DuoReleaseFixture release = new(distilled: true);
        DuoRecipe recipe = new(distilled: true);
        using DuoRecipePipeline pipeline = recipe.Build(
            new RecipeContext { CheckpointPath = release.Release, Backend = _backend }, (_, _) => DuoReleaseFixture.Codecs());
        VideoRequest request = Request((DuoRecipePipeline.RunFolderKey, release.RunFolder)) with { Steps = null };
        VideoEffectiveSettings settings = (await Plan(request, recipe, "duo-v1-distill")).EffectiveSettings;
        List<int> steps = [];

        VideoGenerationResult result = pipeline.Generate(request, settings, new Immediate(p => steps.Add(p.Step)), default);

        Assert.Equal((4, 5f), (settings.Steps, settings.FlowShift!.Value));
        Assert.Equal(DuoReleaseFixture.Frames, result.Frames.Count);
        Assert.Equal(Enumerable.Range(1, 8), steps);
        // Other draws give another clip, so the folder's re-noise reaches the output.
        File.Copy(Path.Combine(release.RunFolder, "rvideo1.bin"), Path.Combine(release.RunFolder, "rvideo0.bin"), overwrite: true);
        VideoGenerationResult other = pipeline.Generate(request, settings, null, default);
        Assert.NotEqual(result.Frames.SelectMany(f => f.Rgb), other.Frames.SelectMany(f => f.Rgb));
        Assert.Throws<ArgumentException>(() => pipeline.Generate(request, settings with { Sampler = "euler" }, null, default));
    }

    /// <summary>The construction-time checks must read the distilled run folder as distilled.</summary>
    [Fact]
    public async Task AServiceBoundDistilledRequestPassesTheConstructionChecks()
    {
        using DuoReleaseFixture release = new(distilled: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "duo-v1-distill", Modality = Modality.Video, LocalPath = release.Release };
        VideoRequest request = Request((DuoRecipePipeline.RunFolderKey, release.RunFolder)) with { Steps = null };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, request);

        using DuoRecipePipeline pipeline = new DuoRecipe(distilled: true).Build(
            new RecipeContext { CheckpointPath = release.Release, Backend = _backend, VideoPlan = plan },
            (_, _) => DuoReleaseFixture.Codecs());

        Assert.NotNull(pipeline);
    }

    [Fact]
    public async Task EachStageRefusesTheOtherStagesRunFolderAndRelease()
    {
        using DuoReleaseFixture release = new(distilled: true);
        DuoRecipe distilled = new(distilled: true);
        using DuoRecipePipeline causalPipeline = Build();
        VideoRequest renoised = Request((DuoRecipePipeline.RunFolderKey, release.RunFolder)) with { Steps = 4, FlowShift = 5f };
        VideoEffectiveSettings settings = (await Plan(renoised)).EffectiveSettings;
        ArgumentException refused = Assert.Throws<ArgumentException>(() => causalPipeline.Generate(renoised, settings, null, default));
        Assert.Contains("renoiseVideo", refused.Message, StringComparison.Ordinal);

        using DuoRecipePipeline distilledPipeline = distilled.Build(
            new RecipeContext { CheckpointPath = release.Release, Backend = _backend }, (_, _) => DuoReleaseFixture.Codecs());
        VideoRequest plain = Request() with { Steps = DuoReleaseFixture.Steps, FlowShift = 1f };
        VideoEffectiveSettings plainSettings = (await Plan(plain, distilled, "duo-v1-distill")).EffectiveSettings;
        refused = Assert.Throws<ArgumentException>(() => distilledPipeline.Generate(plain, plainSettings, null, default));
        Assert.Contains("renoiseVideo", refused.Message, StringComparison.Ordinal);

        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null, distilled: true));
        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(release.Release, null));
    }

    /// <summary>A release folder named with <c>--model-path</c> holds the LoRA, so nothing is left to download.</summary>
    [Theory]
    [InlineData("duo-v1-causal")]
    [InlineData("duo-v1-2-causal")]
    [InlineData("duo-v1-distill")]
    public void AReleaseFolderSatisfiesTheCatalogFiles(string id)
    {
        CatalogEntry entry = ModelCatalog.All.Single(e => e.Id == id);

        Assert.Empty(ModelDownloader.MissingAssets(entry, _release.Release));
    }

    [Theory]
    [InlineData("duo-v1-causal")]
    [InlineData("duo-v1-distill")]
    public void ACataloguedRunIsRefusedUpFrontOnlyWhenItsReleaseFolderHasNoBackbone(string id)
    {
        CatalogEntry entry = ModelCatalog.All.Single(e => e.Id == id);
        ModelSpec Spec(string path) => new() { Requested = id, Modality = Modality.Video, Catalog = entry, LocalPath = path };
        // The release folder, its dcp folder and a file in it, the last two as they are named before any download.
        string[] present = [_release.Release, _release.Dcp, Path.Combine(_release.Dcp, "__0_0.distcp")];
        Assert.All(present, path => Assert.Null(DuoRecipe.BackboneRefusal(Spec(path))));

        string empty = Path.Combine(_release.Root, "empty");
        string[] absent = [empty, Path.Combine(empty, "realization", "dcp"), Path.Combine(empty, "realization", "dcp", "__0_0.distcp")];
        string expected = Path.Combine(empty, "realization", "backbone");
        Assert.All(absent, path => Assert.Contains(expected, DuoRecipe.BackboneRefusal(Spec(path)), StringComparison.Ordinal));
        Assert.Null(DuoRecipe.BackboneRefusal(new ModelSpec { Requested = empty, Modality = Modality.Video, LocalPath = empty }));
        // A LoRA folder on disk under another name is accepted, as construction accepts it.
        string renamed = Path.Combine(_release.Release, "realization", "lora");
        Directory.Move(_release.Dcp, renamed);
        Assert.Null(DuoRecipe.BackboneRefusal(Spec(renamed)));
        Assert.Null(DuoRecipe.BackboneRefusal(Spec(Path.Combine(renamed, "__0_0.distcp"))));
    }

    [Fact]
    public async Task TheDefaultsPlanWithoutIssuesAndAnOffGridFrameCountIsRefused()
    {
        Assert.Empty((await Plan(Request())).Issues);
        Assert.NotEmpty((await Plan(Request() with { Frames = 40 })).Issues);
        Assert.NotEmpty((await Plan(Request() with { InitImage = new ImageData { Rgb = new byte[12], Width = 2, Height = 2 } })).Issues);
    }

    [Fact]
    public async Task ARefusalThatNeedsNoWeightsIsABlockingPlanIssue()
    {
        VideoRequest plain = Request();
        VideoRequest[] refused =
        [
            plain with { Prompt = "a face" }, plain with { NegativePrompt = "blur" }, plain with { CfgScale = 2f },
            plain with { Sampler = "unipc" }, plain with { Scheduler = "karras" }, plain with { AudioFlowShift = 5f },
            plain with { Fps = 30 }, plain with { TrimVideoStartFrames = 1 }, plain with { VideoBoomerang = true },
            plain with { Width = 80 },
        ];

        foreach (VideoRequest request in refused)
        {
            VideoPlan plan = await Plan(request);

            VideoPlanIssue issue = Assert.Single(plan.Issues, i => i.Code == "video.request.unsupported");
            Assert.Equal(VideoPlanIssueSeverity.Error, issue.Severity);
            Assert.False(plan.IsValid);
        }
        // The distilled release runs no named sampler at all.
        VideoPlan distilled = await Plan(plain with { Sampler = "euler" }, new DuoRecipe(distilled: true), "duo-v1-distill");
        Assert.False(distilled.IsValid);
        Assert.True((await Plan(plain with { Sampler = "euler" })).IsValid);
    }

    [Fact]
    public async Task AGenerationReturnsEveryFrameAndTheSoundtrackOnTheVideoClock()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        List<int> steps = [];

        VideoGenerationResult result = pipeline.Generate(request, settings, new Immediate(p => steps.Add(p.Step)), default);

        Assert.Equal(DuoReleaseFixture.Frames, result.Frames.Count);
        Assert.All(result.Frames, f => Assert.Equal((DuoReleaseFixture.Size, DuoReleaseFixture.Size), (f.Width, f.Height)));
        Assert.Equal(24, result.Fps);
        Assert.Equal(new[] { 1, 2, 3, 4 }, steps);
        AudioBuffer audio = result.Audio!;
        Assert.Equal(32000, audio.SampleRate);
        Assert.Equal(2, audio.ChannelCount);
        Assert.Equal(45334, audio.FrameCount);
        // Block 1 starts at sample 22667 and restarts at the first sample of its own decode; channel 1 keeps its own channel.
        Assert.Equal(22666 * 1e-6f, audio.Channels[0][22666] - audio.Channels[0][0], 5);
        float mean = audio.Channels[0][22667];
        Assert.Equal(1000 * 1e-6f, audio.Channels[0][23667] - mean, 5);
        Assert.Equal(0.25f, audio.Channels[1][22667] - mean, 5);
    }

    [Fact]
    public async Task ASecondGenerationOnTheSamePipelineRepeatsTheFirst()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;

        VideoGenerationResult first = pipeline.Generate(request, settings, null, default);
        VideoGenerationResult second = pipeline.Generate(request, settings, null, default);

        Assert.Equal(first.Frames[^1].Rgb, second.Frames[^1].Rgb);
        Assert.Equal(first.Audio!.Channels[0], second.Audio!.Channels[0]);
    }

    /// <summary>The recipe merges the LoRA at load and computes the AdaLN tables from the backbone. A <c>DuoRepack merge --drop-adaln</c> of the
    /// same release in <c>realization/merged</c> with a <c>DuoRepack tables</c> file must give the same frames and audio, bit for bit, while the
    /// host owns none of the merged weights. The weight-byte split is printed as the tiny-config memory measurement.</summary>
    [Fact]
    public async Task AMergedRepackWithTablesGivesTheClipOfTheLoadTimeMerge()
    {
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        VideoGenerationResult expected;
        (long Owned, long Mapped) loadTime;
        using (DuoRecipePipeline pipeline = Build())
        {
            expected = pipeline.Generate(request, settings, null, default);
            loadTime = WeightBytes(pipeline);
        }

        _release.WriteMerged(dropAdaln: true);
        _release.WriteTables(new DuoRecipe().StageTimes);
        Directory.Delete(_release.Backbone, recursive: true);
        Assert.True(DuoAssets.Resolve(_release.Release, null).Merged);
        using DuoRecipePipeline merged = Build();
        VideoGenerationResult result = merged.Generate(request, settings, null, default);
        (long Owned, long Mapped) onDisk = WeightBytes(merged);

        Assert.Equal(expected.Frames.SelectMany(f => f.Rgb).ToArray(), result.Frames.SelectMany(f => f.Rgb).ToArray());
        Assert.Equal(expected.Audio!.Channels[0], result.Audio!.Channels[0]);
        Assert.Equal(expected.Audio.Channels[1], result.Audio.Channels[1]);
        // Both routes hold the same weight set, without any block adaln_proj; the merged route maps the rewritten weights instead of owning them.
        Assert.Equal(loadTime.Owned + loadTime.Mapped, onDisk.Owned + onDisk.Mapped);
        Assert.True(onDisk.Owned < loadTime.Owned, $"merged route owns {onDisk.Owned} bytes, load-time merge {loadTime.Owned}");
        _output.WriteLine($"tiny config, DiT weight bytes: load-time merge owned {loadTime.Owned} + mapped {loadTime.Mapped}; "
            + $"merged on disk owned {onDisk.Owned} + mapped {onDisk.Mapped}. Block adaln_proj in the backbone: {BlockAdalnBytes()} bytes, held by neither.");
    }

    /// <summary>A merge that kept its block <c>adaln_proj</c> and no table file: the tables are computed at load from the merged shards, and the
    /// clip is again that of the load-time merge.</summary>
    [Fact]
    public async Task AMergedRepackThatKeptItsAdalnComputesTheTablesAtLoad()
    {
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        VideoGenerationResult expected;
        using (DuoRecipePipeline pipeline = Build())
        {
            expected = pipeline.Generate(request, settings, null, default);
        }

        _release.WriteMerged(dropAdaln: false);
        using DuoRecipePipeline merged = Build();

        Assert.Equal(expected.Frames.SelectMany(f => f.Rgb).ToArray(),
            merged.Generate(request, settings, null, default).Frames.SelectMany(f => f.Rgb).ToArray());
    }

    /// <summary>The merged-on-disk loader reads only the manifest, the file sizes and the LoRA's hash: it accepts a merge of this release's own
    /// LoRA with the settings the load-time merge uses and refuses anything else before a weight is opened.</summary>
    [Fact]
    public void AMergedFolderIsReadOnlyAsAMergeOfThisReleasesOwnLora()
    {
        _release.WriteMerged(dropAdaln: true);
        string manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        string manifest = File.ReadAllText(manifestPath);
        DuoAssets assets = DuoAssets.Resolve(_release.Release, null);
        Assert.True(assets.Merged);
        Assert.Equal((DuoReleaseFixture.Heads, DuoReleaseFixture.HeadDim), assets.MergedGeometry);
        Assert.Equal(DuoRepackManifest.BackboneIdentity(_release.Backbone), assets.BackboneIdentity);
        Assert.All(assets.BackboneShards, s => Assert.Equal(_release.Merged, Path.GetDirectoryName(s)));
        Assert.Null(assets.AdalnTables);
        // The catalog check accepts a release that holds only the merge.
        Directory.Delete(_release.Backbone, recursive: true);
        CatalogEntry entry = ModelCatalog.All.Single(e => e.Id == "duo-v1-causal");
        Assert.Null(DuoRecipe.BackboneRefusal(new ModelSpec { Requested = entry.Id, Modality = Modality.Video, Catalog = entry, LocalPath = _release.Release }));

        string Refusal() => Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null)).Message;
        void Edited(string from, string to) => File.WriteAllText(manifestPath, manifest.Replace(from, to, StringComparison.Ordinal));
        string sha = DuoRepackManifest.LoraDataSha256(_release.Dcp);
        Edited(sha, new string('0', 64));
        Assert.Contains("Merge this release's own LoRA", Refusal(), StringComparison.Ordinal);
        Edited(DuoRepackManifest.LoraSha256Source, "other");
        Assert.Contains("does not record which LoRA", Refusal(), StringComparison.Ordinal);
        Edited("DuoRepack merge", "DuoRepack tables");
        Assert.Contains("not 'DuoRepack merge'", Refusal(), StringComparison.Ordinal);
        Edited("\"models.student.\"", "\"models.generator.\"");
        Assert.Contains("Merge again without --alpha", Refusal(), StringComparison.Ordinal);
        Edited("\"alpha\": \"\"", "\"alpha\": \"64\"");
        Assert.Contains("Merge again without --alpha", Refusal(), StringComparison.Ordinal);
        Edited("\"HeadInterleaved\"", "\"Blocks\"");
        Assert.Contains("Merge again without --alpha", Refusal(), StringComparison.Ordinal);
        Edited($"\"{DuoRepackManifest.HeadsNote}\"", "\"other\"");
        Assert.Contains($"does not record '{DuoRepackManifest.HeadsNote}'", Refusal(), StringComparison.Ordinal);
        File.WriteAllText(manifestPath, manifest);
        string shard = Path.Combine(_release.Merged, "model-00002-of-00002.safetensors");
        byte[] bytes = File.ReadAllBytes(shard);
        File.AppendAllText(shard, " ");
        Assert.Contains("changed after the merge", Refusal(), StringComparison.Ordinal);
        File.WriteAllBytes(shard, bytes);
        string index = Path.Combine(_release.Merged, "model.safetensors.index.json");
        File.Move(index, index + ".gone");
        Assert.Contains("missing", Refusal(), StringComparison.Ordinal);
        File.Move(index + ".gone", index);
        File.Delete(manifestPath);
        Assert.Contains("DuoRepack merge", Refusal(), StringComparison.Ordinal);
    }

    /// <summary>The distilled release refuses a merge recorded under the causal family, and the model refuses a merge made with other heads.</summary>
    [Fact]
    public void AMergeOfAnotherFamilyOrGeometryIsRefused()
    {
        using DuoReleaseFixture distilled = new(distilled: true);
        distilled.WriteMerged(dropAdaln: false);
        Assert.NotNull(DuoAssets.Resolve(distilled.Release, null, distilled: true).MergedGeometry);
        string manifestPath = Path.Combine(distilled.Merged, DuoRepackManifest.FileName);
        File.WriteAllText(manifestPath, File.ReadAllText(manifestPath).Replace("\"models.generator.\"", "\"models.student.\"", StringComparison.Ordinal));
        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(distilled.Release, null, distilled: true));

        _release.WriteMerged(dropAdaln: false);
        manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        File.WriteAllText(manifestPath, File.ReadAllText(manifestPath).Replace(
            $"\"{DuoRepackManifest.HeadsNote}\": \"{DuoReleaseFixture.Heads}\"", $"\"{DuoRepackManifest.HeadsNote}\": \"4\"", StringComparison.Ordinal));
        Assert.Contains("reordered qkv as 4 heads", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ATableFileMustHoldTheStageInBf16FromThisBackbone()
    {
        _release.WriteMerged(dropAdaln: true);
        Assert.Contains("DuoRepack tables --stage causal", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);

        // A table file of the distilled grid lacks most causal times.
        _release.WriteTables(new DuoRecipe(distilled: true).StageTimes);
        Assert.Contains("--stage causal", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);
        // F32 tables would make this route round differently from the load-time one.
        _release.WriteTables(new DuoRecipe().StageTimes, DuoAdalnPrecision.F32);
        Assert.Contains("needs Bf16Reference tables", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);
        // Tables of another backbone: the merge recorded this one.
        string manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        _release.WriteTables(new DuoRecipe().StageTimes);
        string identity = DuoRepackManifest.BackboneIdentity(_release.Backbone);
        File.WriteAllText(manifestPath, File.ReadAllText(manifestPath).Replace(identity, "index:other", StringComparison.Ordinal));
        Assert.Contains("of backbone", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);
    }

    /// <summary>The tables hold the release's own grid, and only the step counts whose F32 grid lies on it bit for bit run: at shift 1 the causal
    /// stage takes 1, 2, 5, 25 and 50 (10 is not, by rounding), the distilled stage at shift 5 takes 1, 2 and 4. Another count is refused by the
    /// run check, which a service-bound plan runs before the weights load, naming the counts that fit.</summary>
    [Fact]
    public async Task ARunWhoseGridTheTablesDoNotHoldIsRefusedNamingTheStepsThatFit()
    {
        Assert.Equal(new[] { 1, 2, 5, 25, 50 }, DuoRunInput.StepsOnStageGrid(DuoSchedule.CausalShift, distilled: false).ToArray());
        Assert.Equal(new[] { 1, 2, 4 }, DuoRunInput.StepsOnStageGrid(DuoSchedule.DistillShift, distilled: true).ToArray());
        Assert.NotNull(DuoRunInput.MissingTime(DuoSchedule.Grid(10, DuoSchedule.CausalShift), new DuoRecipe().StageTimes));

        string manifest = Path.Combine(_release.RunFolder, "manifest.json");
        File.WriteAllText(manifest, File.ReadAllText(manifest).Replace("\"steps\": 2", "\"steps\": 3", StringComparison.Ordinal));
        VideoRequest request = Request() with { Steps = 3 };
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        ArgumentException error = Assert.Throws<ArgumentException>(() => DuoRunInput.Read(request, settings, Config()));
        Assert.Contains("the steps that fit are: 1, 2, 5, 25, 50", error.Message, StringComparison.Ordinal);

        // A service-bound plan is refused at construction, before the tables are computed or the LoRA merged.
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video, LocalPath = _release.Release };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, request);
        DuoReleaseFixture.WriteLora(_release.Dcp, "models.generator.");
        File.Delete(Path.Combine(_release.Release, "realization", "complete.json"));
        error = Assert.Throws<ArgumentException>(() => new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = _backend, VideoPlan = plan }, (_, _) => DuoReleaseFixture.Codecs()));
        Assert.Contains("steps that fit", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The plain <c>adaln_proj</c> linear route, recipe level: a transformer built from the offline repack with its block <c>adaln_proj</c>
    /// and no tables, driven by its own session, against the recipe (load-time merge, BF16-reference tables). The two differ only by the tables'
    /// BF16 rounding, so the soundtrack (the fake codec's window means) agrees to a bound and the difference is printed.</summary>
    [Fact]
    public async Task TheRecipeStaysCloseToThePlainAdalnLinearRoute()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        VideoGenerationResult result = pipeline.Generate(request, settings, null, default);

        string repacked = Path.Combine(_release.Root, "repacked");
        using (DuoLoraSource lora = DuoLoraSource.FromDcp(_release.Dcp))
        {
            DuoRepacker.MergeBackbone(_release.Backbone, lora, repacked,
                new DuoMergeOptions { Heads = DuoReleaseFixture.Heads, HeadDim = DuoReleaseFixture.HeadDim });
        }
        using CheckpointSource source = CheckpointSource.OpenShards(HfCheckpointDirectory.WeightFiles(repacked));
        using MiniMaxH3Transformer transformer = MiniMaxH3Components.BuildTransformer(source, DType.F32,
            out MiniMaxH3Config config, out Dictionary<string, Tensor> weights);
        transformer.LoadWeights(weights);
        DuoRunInput input = DuoRunInput.Read(request, settings, config);
        DuoCodecs codecs = DuoReleaseFixture.Codecs();
        using DuoStreamCache cache = new(_backend, config.NumLayers, DuoReleaseFixture.Inner, input.CacheRows);
        using Diffusion.Models.Vae.DuoVideoStreamDecoder video = codecs.Video(_backend);
        using DuoAudioStreamDecoder audio = codecs.Audio(_backend);
        DuoOutput linear = new DuoSession(transformer, _backend, config, input.Sample, DuoRopePolicy.New, cache, video, audio).Run(input.Run);

        float[] expected = DuoRecipePipeline.Soundtrack(linear.Audio).Channels[0], got = result.Audio!.Channels[0];
        Assert.Equal(expected.Length, got.Length);
        float diff = expected.Zip(got, (a, b) => MathF.Abs(a - b)).Max();
        int pixels = linear.Video.SelectMany(b => b.Rgb).Zip(result.Frames.SelectMany(f => f.Rgb), (a, b) => Math.Abs(a - b)).Max();
        _output.WriteLine($"recipe (BF16-reference tables) vs plain adaln_proj linear: soundtrack max |diff| {diff:E3}, frame max byte diff {pixels}.");
        Assert.True(diff <= 1e-3f, $"soundtrack max |diff| {diff}");
        Assert.True(pixels <= 2, $"frame max byte diff {pixels}");
    }

    private static (long Owned, long Mapped) WeightBytes(DuoRecipePipeline pipeline)
    {
        long owned = 0, mapped = 0;
        foreach (Tensor tensor in pipeline.Transformer.EnumerateWeights())
        {
            long bytes = tensor.DType.ComputeByteCount(tensor.ElementCount);
            if (tensor.OwnsMemory)
            {
                owned += bytes;
            }
            else
            {
                mapped += bytes;
            }
        }
        return (owned, mapped);
    }

    private static long BlockAdalnBytes() => DuoReleaseFixture.Layers * 18L * DuoReleaseFixture.Hidden * 6 * sizeof(ushort);

    [Fact]
    public async Task TheShortestWindowHoldsTwoBlocksAndStillPublishesEveryBlock()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request((DuoRecipePipeline.WindowFramesKey, 34));
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;

        // A two-block window holds the current block beside the one before it, so the cache has room for both (the commit of block 1 sits beside
        // block 0, as upstream's does). Eviction itself is DuoChunkSessionTests and DuoRolloutParityTests; this run has two blocks.
        Assert.Equal(4 + 3 + (2 * 78), DuoRunInput.Read(request, settings, Config()).CacheRows);
        Assert.Equal(DuoReleaseFixture.Frames, pipeline.Generate(request, settings, null, default).Frames.Count);
    }

    /// <summary>A three-block run under a two-block window evicts block 0 before block 2 is denoised, so the window reaches the recipe's output:
    /// block 0's frames equal the run that keeps all history (the decoder reads one block ahead, so they see blocks 0 and 1 only), later ones differ.</summary>
    [Fact]
    public async Task AWindowShorterThanTheRunEvictsBeforeTheLastBlock()
    {
        string folder = Path.Combine(_release.Root, "three-blocks");
        DuoReleaseFixture.WriteRun(folder, distilled: false, blocks: 3);
        using DuoRecipePipeline pipeline = Build();
        VideoRequest Three(int window) => Request((DuoRecipePipeline.WindowFramesKey, window)) with
        {
            Frames = 51, Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = folder, [DuoRecipePipeline.WindowFramesKey] = window },
        };
        VideoEffectiveSettings settings = (await Plan(Three(34))).EffectiveSettings;
        Assert.Equal(4 + 3 + (2 * 78), DuoRunInput.Read(Three(34), settings, Config()).CacheRows);
        Assert.Equal(4 + 3 + (3 * 78), DuoRunInput.Read(Three(-1), settings, Config()).CacheRows);

        IReadOnlyList<VideoFrame> windowed = pipeline.Generate(Three(34), settings, null, default).Frames;
        IReadOnlyList<VideoFrame> kept = pipeline.Generate(Three(-1), settings, null, default).Frames;
        Assert.Equal(51, windowed.Count);
        for (int frame = 0; frame < 17; frame++)
        {
            Assert.Equal(kept[frame].Rgb, windowed[frame].Rgb);
        }
        Assert.Contains(Enumerable.Range(17, 34), frame => !kept[frame].Rgb.AsSpan().SequenceEqual(windowed[frame].Rgb));
    }

    [Fact]
    public async Task ACancelledGenerationThrowsAndThePipelineStillRuns()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        using CancellationTokenSource cancel = new();

        Assert.ThrowsAny<OperationCanceledException>(
            () => pipeline.Generate(request, settings, new Immediate(_ => cancel.Cancel()), cancel.Token));
        Assert.Equal(DuoReleaseFixture.Frames, pipeline.Generate(request, settings, null, default).Frames.Count);
    }

    [Fact]
    public async Task ARequestDuoCannotHonourIsRefused()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        void Refused(VideoRequest r, VideoEffectiveSettings s) =>
            Assert.Throws<ArgumentException>(() => pipeline.Generate(r, s, null, default));

        Refused(request with { Prompt = "a face" }, settings);
        Refused(request with { Extra = new Dictionary<string, object>() }, settings);
        Refused(request with { TrimVideoStartFrames = 1 }, settings);
        Refused(request with { Fps = 30 }, settings);
        Refused(request, settings with { Steps = 3 });
        Refused(request, settings with { FlowShift = 5f });
        Refused(request, settings with { CfgScale = 2f });
        Refused(request, settings with { Sampler = "unipc" });
        Refused(request, settings with { Scheduler = "karras" });
        Refused(request, settings with { Frames = 51 });
        Refused(request, settings with { Width = 80 });
        Refused(Request((DuoRecipePipeline.WindowFramesKey, 17)), settings);
        // A history past the cached forward's row limit is refused before any work.
        Refused(request, settings with { Width = 2048, Height = 2048 });
    }

    /// <summary>A portrait named by the run folder, or given as the request's reference image, is fitted and encoded by the video VAE's encoder at
    /// generation, and gives the clip of the same portrait encoded ahead into the folder's referenceVideo (the expert input). Another portrait
    /// gives another clip, so the reference reaches the output.</summary>
    [Fact]
    public async Task APortraitInTheFolderOrOnTheRequestGivesTheClipOfItsEncodedRows()
    {
        MiniMaxH3VideoVaeEncoder encoder = DuoReleaseFixture.ReferenceEncoder();
        using DuoRecipePipeline pipeline = new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = _backend }, (_, _) => DuoReleaseFixture.Codecs(encoder));
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        const int width = 90, height = 70;
        byte[] portrait = DuoReleaseFixture.Portrait(width, height, seed: 3);
        byte[] fitted = DuoReferenceImage.Fit(portrait, width, height, DuoReleaseFixture.Size, DuoReleaseFixture.Size);
        float[] rows = DuoReferenceImage.EncodeRows(_backend, encoder, fitted, DuoReleaseFixture.Size, DuoReleaseFixture.Size, new MiniMaxH3Config());
        byte[] bytes = new byte[rows.Length * sizeof(float)];
        Buffer.BlockCopy(rows, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(Path.Combine(_release.RunFolder, "reference.bin"), bytes);
        VideoGenerationResult encoded = pipeline.Generate(request, settings, null, default);

        string manifestPath = Path.Combine(_release.RunFolder, "manifest.json");
        string manifest = File.ReadAllText(manifestPath);
        File.WriteAllBytes(Path.Combine(_release.RunFolder, "portrait.png"), PngEncoder.Encode(portrait, width, height));
        File.WriteAllText(manifestPath, manifest.Replace("\"referenceVideo\": \"reference.bin\"", "\"referenceImage\": \"portrait.png\"",
            StringComparison.Ordinal));
        VideoGenerationResult fromFolder = pipeline.Generate(request, settings, null, default);

        File.WriteAllText(manifestPath, manifest.Replace("\"referenceVideo\": \"reference.bin\", ", "", StringComparison.Ordinal));
        VideoRequest withImage = request with { ReferenceImages = [new ImageData { Rgb = portrait, Width = width, Height = height }] };
        VideoPlan plan = await Plan(withImage);
        Assert.True(plan.IsValid, string.Join("; ", plan.Issues.Select(i => i.Message)));
        VideoGenerationResult fromRequest = pipeline.Generate(withImage, plan.EffectiveSettings, null, default);

        VideoRequest other = request with
        {
            ReferenceImages = [new ImageData { Rgb = DuoReleaseFixture.Portrait(width, height, seed: 4), Width = width, Height = height }],
        };
        VideoGenerationResult fromOther = pipeline.Generate(other, plan.EffectiveSettings, null, default);

        foreach (VideoGenerationResult result in new[] { fromFolder, fromRequest })
        {
            Assert.Equal(encoded.Frames.SelectMany(f => f.Rgb), result.Frames.SelectMany(f => f.Rgb));
            Assert.Equal(encoded.Audio!.Channels[0], result.Audio!.Channels[0]);
        }
        Assert.NotEqual(encoded.Audio!.Channels[0], fromOther.Audio!.Channels[0]);
    }

    /// <summary>The reference comes one way only, a portrait needs an encoder, and the folder's portrait must decode.</summary>
    [Fact]
    public async Task AReferenceGivenTwiceOrNotAtAllOrUnencodableIsRefused()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        ImageData image = new() { Rgb = DuoReleaseFixture.Portrait(64, 64, seed: 5), Width = 64, Height = 64 };
        string manifestPath = Path.Combine(_release.RunFolder, "manifest.json");
        string manifest = File.ReadAllText(manifestPath);
        File.WriteAllBytes(Path.Combine(_release.RunFolder, "portrait.png"), PngEncoder.Encode(image.Rgb, 64, 64));

        ArgumentException twice = Assert.Throws<ArgumentException>(
            () => pipeline.Generate(request with { ReferenceImages = [image] }, settings, null, default));
        Assert.Contains("one reference", twice.Message, StringComparison.Ordinal);
        // Both refusals are blocking plan issues, before any weights load.
        Assert.False((await Plan(request with { ReferenceImages = [image] })).IsValid);
        Assert.False((await Plan(request with { ReferenceImages = [image, image] })).IsValid);

        File.WriteAllText(manifestPath, manifest.Replace("\"referenceVideo\": \"reference.bin\"",
            "\"referenceVideo\": \"reference.bin\", \"referenceImage\": \"portrait.png\"", StringComparison.Ordinal));
        Assert.Contains("both", Assert.Throws<InvalidDataException>(() => pipeline.Generate(request, settings, null, default)).Message,
            StringComparison.Ordinal);

        File.WriteAllText(manifestPath, manifest.Replace("\"referenceVideo\": \"reference.bin\", ", "", StringComparison.Ordinal));
        Assert.Contains("needs a reference", Assert.Throws<ArgumentException>(() => pipeline.Generate(request, settings, null, default)).Message,
            StringComparison.Ordinal);

        // The fake codecs carry no encoder, as a decode-only VAE file would.
        File.WriteAllText(manifestPath, manifest.Replace("\"referenceVideo\": \"reference.bin\"", "\"referenceImage\": \"portrait.png\"",
            StringComparison.Ordinal));
        Assert.Throws<NotSupportedException>(() => pipeline.Generate(request, settings, null, default));
        File.WriteAllBytes(Path.Combine(_release.RunFolder, "portrait.png"), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
        Assert.Contains("referenceImage", Assert.Throws<InvalidDataException>(() => pipeline.Generate(request, settings, null, default)).Message,
            StringComparison.Ordinal);
    }

    /// <summary>The outside file holds 3 bytes, so a reader that sized it would complain about its rows and not its place.</summary>
    [Fact]
    public async Task AManifestNameOutsideTheRunFolderOrAMalformedManifestIsRefused()
    {
        using DuoRecipePipeline pipeline = Build();
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        string outside = Path.Combine(_release.Root, "outside.bin");
        File.WriteAllBytes(outside, [1, 2, 3]);
        string path = Path.Combine(_release.RunFolder, "manifest.json");
        string manifest = File.ReadAllText(path);
        string Refusal() => Assert.Throws<InvalidDataException>(() => pipeline.Generate(request, settings, null, default)).Message;

        foreach (string field in new[] { "shared.bin", "body1.bin" })
        {
            foreach (string name in new[] { "../outside.bin", outside.Replace('\\', '/') })
            {
                File.WriteAllText(path, manifest.Replace($"\"{field}\"", $"\"{name}\"", StringComparison.Ordinal));
                Assert.Contains("run folder", Refusal(), StringComparison.Ordinal);
            }
        }
        File.WriteAllText(path, "{ not json");
        Assert.Contains("not a run manifest", Refusal(), StringComparison.Ordinal);
        File.Delete(path);
        Assert.Contains("does not exist", Refusal(), StringComparison.Ordinal);
    }

    [Fact]
    public void TheReleaseResolvesFromItsFolderItsDcpFolderOrTheDistcpFile()
    {
        foreach (string path in new[] { _release.Release, _release.Dcp, Path.Combine(_release.Dcp, "__0_0.distcp") })
        {
            DuoAssets assets = DuoAssets.Resolve(path, null);
            Assert.Equal(_release.Dcp, assets.LoraDirectory);
            Assert.Equal(2, assets.BackboneShards.Count);
        }
    }

    [Fact]
    public void ADistilledStageARepackASingleFileAndAMissingCodecAreRefused()
    {
        string manifest = Path.Combine(_release.Release, "realization", "complete.json");
        File.WriteAllText(manifest, """{ "stage": "dmd" }""");
        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null));
        File.Delete(manifest);

        string repack = Path.Combine(_release.Backbone, DuoRepackManifest.FileName);
        File.WriteAllText(repack, "{}");
        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null));
        File.Delete(repack);

        File.Delete(Path.Combine(_release.Backbone, "model-00001-of-00002.safetensors"));
        File.Move(Path.Combine(_release.Backbone, "model-00002-of-00002.safetensors"),
            Path.Combine(_release.Backbone, "h3.safetensors"));
        Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null));

        File.Copy(Path.Combine(_release.Backbone, "h3.safetensors"), Path.Combine(_release.Backbone, "h3-2.safetensors"));
        File.Delete(Path.Combine(_release.Release, "codec", "audio_vae", "diffusion_pytorch_model.safetensors"));
        Assert.Throws<FileNotFoundException>(() => DuoAssets.Resolve(_release.Release, null));
    }

    /// <summary>Without a stage manifest, the LoRA's key prefix still tells a distilled checkpoint apart.</summary>
    [Fact]
    public void ADistilledLoraWithoutAStageManifestIsRefusedAtConstruction()
    {
        File.Delete(Path.Combine(_release.Release, "realization", "complete.json"));
        DuoReleaseFixture.WriteLora(_release.Dcp, "models.generator.");

        InvalidDataException error = Assert.Throws<InvalidDataException>(() => Build());
        Assert.Contains("models.student.", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The LoRA here is a distilled one, which only the merge reads: a request refusal that arrives instead of that error was made
    /// before the merge.</summary>
    [Fact]
    public async Task AServiceBoundRequestThatCannotRunIsRefusedAtConstructionBeforeTheMerge()
    {
        File.Delete(Path.Combine(_release.Release, "realization", "complete.json"));
        DuoReleaseFixture.WriteLora(_release.Dcp, "models.generator.");
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video, LocalPath = _release.Release };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, Request() with { Prompt = "a face" });

        ArgumentException error = Assert.Throws<ArgumentException>(() => new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = _backend, VideoPlan = plan },
            (_, _) => DuoReleaseFixture.Codecs()));

        Assert.Contains("no prompt", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task APeakPastTheAvailableMemoryIsRefusedByTheWindowName()
    {
        DuoRunInput input = DuoRunInput.Read(Request(), (await Plan(Request())).EffectiveSettings, Config());
        MiniMaxH3Config config = Config() with
        {
            NumLayers = DuoReleaseFixture.Layers, NumAttentionHeads = DuoReleaseFixture.Heads,
            AttentionHeadDim = DuoReleaseFixture.HeadDim,
        };
        long history = input.HistoryBytes(config);
        Assert.Equal(input.CacheRows * 2L * 2 * 192 * 4, history);
        DuoMemoryPlan plan = DuoMemoryPlan.For(input, config, codecBytes: 1L << 30, largestCodecWeightBytes: 1L << 20, decodeBytes: 1L << 20,
            backend: null);
        Assert.Equal(history + (1L << 30) + (1L << 20) + DuoMemoryPlan.DecodeHeadroomBytes, plan.PlacedDecodePeakBytes);
        Assert.Equal(history + (2L << 20) + DuoMemoryPlan.DecodeHeadroomBytes, plan.StreamedDecodePeakBytes);
        long needed = Math.Max(plan.DenoisePeakBytes, plan.StreamedDecodePeakBytes);

        // Short of the run with its decode unplaced is refused; the pool's unused reserve counts as available; no figure means no check.
        ArgumentException error = Assert.Throws<ArgumentException>(
            () => plan.RequireFits(new DeviceMemoryUsage(needed - 1, 2 * needed, -1, -1, -1, -1), 64, 64));
        Assert.Contains(DuoRecipePipeline.WindowFramesKey, error.Message, StringComparison.Ordinal);
        Assert.Equal(needed >= plan.PlacedDecodePeakBytes + DuoMemoryPlan.PlacementMarginBytes, plan.RequireFits(new DeviceMemoryUsage(needed - 1, 2 * needed, 10, 9, 0, 0), 64, 64));
        long placed = Math.Max(needed, plan.PlacedDecodePeakBytes + DuoMemoryPlan.PlacementMarginBytes);
        Assert.True(plan.RequireFits(new DeviceMemoryUsage(placed, 2 * placed, -1, -1, -1, -1), 64, 64));
        Assert.True(plan.RequireFits(new DeviceMemoryUsage(0, 0, -1, -1, -1, -1), 64, 64));

        // The video decoder stays resident only with a memory figure, where it is allowed, when it fits with a streamed DiT's per-op upload, and
        // when it does not cost the DiT its residency.
        DuoMemoryPlan kept = plan with { OtherCodecBytes = 1L << 10, StreamedDitUploadBytes = 1L << 20 };
        Assert.Equal(Math.Max(kept.DenoisePeakBytes + kept.CodecBytes, kept.PlacedDecodePeakBytes + kept.OtherCodecBytes), kept.ResidentPeakBytes);
        static bool Streams(long peak) => false;
        long streamedFit = kept.ResidentPeakBytes + kept.StreamedDitUploadBytes + DuoMemoryPlan.PlacementMarginBytes;
        Assert.Equal(DuoDecoderPlacement.Resident, kept.Decide(streamedFit, true, "", Streams).Placement);
        Assert.Contains("resident for the run", kept.Decide(streamedFit, true, "", Streams).Reason, StringComparison.Ordinal);
        Assert.Equal(DuoDecoderPlacement.PerCall, kept.Decide(streamedFit - 1, true, "", Streams).Placement);
        Assert.Equal(DuoDecoderPlacement.Resident, kept.Decide(streamedFit - kept.StreamedDitUploadBytes, true, "", _ => true).Placement);
        DuoDecoderDecision noFigure = kept.Decide(null, true, "", Streams);
        Assert.Equal(DuoDecoderPlacement.PerCall, noFigure.Placement);
        Assert.Contains("no memory figure", noFigure.Reason, StringComparison.Ordinal);
        DuoDecoderDecision notAllowed = kept.Decide(1L << 50, false, "not on CUDA", Streams);
        Assert.Equal(DuoDecoderPlacement.PerCall, notAllowed.Placement);
        Assert.Contains("not on CUDA", notAllowed.Reason, StringComparison.Ordinal);
        // A DiT that stays resident beside the per-call peak but not beside the resident one keeps the decoder per call.
        DuoDecoderDecision ditFirst = kept.Decide(1L << 50, true, "", peak => peak <= kept.PeakBytes(DuoDecoderPlacement.PerCall));
        Assert.Equal(DuoDecoderPlacement.PerCall, ditFirst.Placement);
        Assert.Contains("stream the DiT", ditFirst.Reason, StringComparison.Ordinal);
        Assert.True(ditFirst.DitResident);
        // That DiT check keeps the margin too: a DiT that fits beside the resident peak with nothing to spare keeps the decoder per call.
        Assert.Equal(DuoDecoderPlacement.PerCall, kept.Decide(1L << 50, true, "", peak => peak <= kept.ResidentPeakBytes).Placement);
        DuoDecoderDecision withMargin = kept.Decide(1L << 50, true, "", peak => peak <= kept.ResidentPeakBytes + DuoMemoryPlan.PlacementMarginBytes);
        Assert.Equal(DuoDecoderPlacement.Resident, withMargin.Placement);
        Assert.True(withMargin.DitResident);
        Assert.False(kept.Decide(streamedFit, true, "", Streams).DitResident);
        Assert.Equal(DuoDecoderPlacement.Streamed, kept.Decide(kept.PlacedDecodePeakBytes, true, "", Streams).Placement);
    }

    [Fact]
    public async Task IntentRowsWrittenByTheIntentAreWhatTheRunFolderReads()
    {
        // B5's output contract: the Intent's shared and body rows, written into the run folder, are the rows the recipe reads.
        int width = DuoReleaseFixture.TextDim;
        float[] shared = [.. Enumerable.Range(0, 4 * width).Select(i => i * 0.5f)];
        float[][] bodies = [[.. Enumerable.Range(0, width).Select(i => -i - 1f)], [.. Enumerable.Range(0, 3 * width).Select(i => i + 100f)]];
        HartsyInference.Engine.Features.DuoIntent.DuoIntentRunRows.Write(_release.RunFolder, shared, bodies, width);

        DuoRunInput input = DuoRunInput.Read(Request(), (await Plan(Request())).EffectiveSettings, Config());
        Assert.Equal(4, input.Sample.SharedDescriptionRows + input.Sample.SharedCueRows);
        Assert.Equal([1, 3], input.Sample.Blocks.Select(b => b.BodyTextRows));
        Assert.Equal(shared, input.Run.SharedText);
        Assert.Equal(bodies[0], input.Run.BodyText[0]);
        Assert.Equal(bodies[1], input.Run.BodyText[1]);
    }

    [Fact]
    public void TheSoundtrackKeepsEachBlocksOwnSpanOfTheClock()
    {
        Assert.Equal(new long[] { 0, 22667, 45334, 68000 }, Enumerable.Range(0, 4).Select(DuoRecipePipeline.FirstSample).ToArray());
    }

    private DuoRecipePipeline Build() => new DuoRecipe().Build(
        new RecipeContext { CheckpointPath = _release.Release, Backend = _backend }, (_, _) => DuoReleaseFixture.Codecs());

    private VideoRequest Request(params (string Key, object Value)[] extra)
    {
        Dictionary<string, object> options = new() { [DuoRecipePipeline.RunFolderKey] = _release.RunFolder };
        foreach ((string key, object value) in extra)
        {
            options[key] = value;
        }
        return new VideoRequest
        {
            Prompt = "", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Frames = DuoReleaseFixture.Frames,
            Steps = DuoReleaseFixture.Steps, Seed = 1, Extra = options,
        };
    }

    private static MiniMaxH3Config Config() => new()
    {
        TextDim = DuoReleaseFixture.TextDim, LatentsDim = 24, HasAudio = true, AudioLatentsDim = 32,
    };

    private static Task<VideoPlan> Plan(VideoRequest request) => Plan(request, new DuoRecipe(), "duo-v1-causal");

    private static Task<VideoPlan> Plan(VideoRequest request, DuoRecipe recipe, string id)
    {
        ModelSpec spec = new() { Requested = id, Modality = Modality.Video };
        return VideoProfileResolver.ResolveAsync(spec, request, VideoRecipeDeclaration.For(recipe, id, null, recipe.Supports), default);
    }

    private sealed class Immediate(Action<StepPreview> report) : IProgress<StepPreview>
    {
        public void Report(StepPreview value) => report(value);
    }
}
