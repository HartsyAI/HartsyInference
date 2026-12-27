using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

public sealed class VisionMemoryCliTests
{
    [Theory]
    [InlineData("matting", VisionMode.Matting)]
    [InlineData("removebg", VisionMode.BackgroundRemoval)]
    public void BiRefNetPreviewUsesTheVisionCommandOperations(string mode, VisionMode expected)
    {
        MemoryPlanCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<MemoryPlanCommand.Settings>("plan", (_, settings) => { parsed = settings; return 0; });
        });
        Assert.Equal(0, app.Run(["plan", "--model", "birefnet-512", "--modality", "vision", "--vision-mode", mode,
            "--width", "12000", "--height", "8000"]));
        Assert.NotNull(parsed);
        MemoryEstimateRequest estimate = parsed.Estimate();
        Assert.Equal(expected, estimate.VisionMode);
        Assert.Equal((12000, 8000), (estimate.Width, estimate.Height));
    }

    [Fact]
    public void BiRefNetPreviewPreservesOmissionAndRejectsUnsupportedModes()
    {
        Assert.Null(new MemoryPlanCommand.Settings { Modality = Modality.Vision, Width = 2, Height = 1 }.Estimate().VisionMode);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { VisionMode = "matting" }.Estimate());
        foreach (string mode in new[] { "detect", "invalid" })
            Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings
            {
                Modality = Modality.Vision, Width = 2, Height = 1, Model = "birefnet", VisionMode = mode,
            }.Estimate());
    }

    [Fact]
    public void Sam3ConfidenceMatchesTheRunnerThreshold()
    {
        MemoryPlanCommand.Settings plan = new() { Model = "sam3", Modality = Modality.Vision, Width = 12, Height = 10, Threshold = 0.625 };
        Assert.Equal(0.625, plan.Estimate().Threshold);
    }

    [Theory]
    [InlineData("dinov2", "embed")]
    [InlineData("Vision/Dinov2/model.safetensors", "embed")]
    [InlineData(@"C:\Samples\facebook\dinov2-base\model.safetensors", "embed")]
    [InlineData("dinov3-vitl16", "embed")]
    [InlineData("Vision/Dinov3/model.safetensors", "embed")]
    [InlineData("grounding-dino", "detect")]
    [InlineData("Vision/Grounding-DINO/model.safetensors", "detect")]
    public void DinoEmbeddersAndDetectorsSelectDifferentOperations(string model, string expected)
        => Assert.Equal(expected, VisionCommand.InferMode(model));

    [Theory]
    [InlineData("", "DINOv2")]
    [InlineData("pretrained.", null)]
    public void VisionAndMemoryPlanRecognizeOnlyAStandaloneDinov2Path(string prefix, string? family)
    {
        string path = Path.Combine(Path.GetTempPath(), "paint-dino-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            using Tensor marker = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                [prefix + "embeddings.cls_token"] = marker,
                [prefix + "embeddings.position_embeddings"] = marker,
                [prefix + "embeddings.patch_embeddings.projection.weight"] = marker,
                [prefix + "encoder.layer.0.norm1.weight"] = marker,
                [prefix + "encoder.layer.0.attention.attention.query.weight"] = marker,
            });
            VisionCommand.Settings vision = new() { ModelPath = path };
            MemoryPlanCommand.Settings preview = new() { Modality = Modality.Vision, ModelPath = path, Width = 4, Height = 2 };
            Assert.Equal("embed", VisionCommand.InferMode(vision.Model));
            Assert.Equal(family, VisionService.DinoEmbedding(ModelResolver.Resolve(vision.Model, path, Modality.Vision)));
            Assert.Equal(family, VisionService.DinoEmbedding(ModelResolver.Resolve(preview.Model, path, preview.Modality)));
            ModelSpec local = ModelResolver.Resolve(path, null, Modality.Vision);
            Assert.Equal(family, VisionService.DinoEmbedding(local));
            Assert.Equal(family is null ? "detect" : "embed", VisionCommand.InferMode(path, local));
            Assert.Null(VisionService.DinoEmbedding(ModelResolver.Resolve("siglip", path, Modality.Vision)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void VisionAndPreviewPassTheSamePolicyToTheEngine()
    {
        Assert.Null(new VisionCommand.Settings().Policy());
        VisionCommand.Settings vision = new()
        {
            Devices = "cuda:0,cuda:1", PrimaryDevice = "cuda:1", CpuCompute = "off", CpuFallback = "off",
        };
        MemoryPlanCommand.Settings plan = new()
        {
            Modality = Modality.Vision, Width = 32, Height = 32,
            Devices = vision.Devices, PrimaryDevice = vision.PrimaryDevice,
            CpuCompute = vision.CpuCompute, CpuFallback = vision.CpuFallback,
        };
        Assert.Equal(JsonSerializer.Serialize(vision.Policy()), JsonSerializer.Serialize(plan.Estimate().Memory));
    }

    [Fact]
    public void StandaloneVisionParsesTheHostAndDeviceBudgetsUsedInPreview()
    {
        VisionCommand.Settings? parsed = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<VisionCommand.Settings>("vision", (_, settings) =>
            {
                parsed = settings;
                return 0;
            });
        });
        int result = app.Run(["vision", "fixture.png", "--model", "dinov3-vitl16", "--backend", "cpu",
            "--ram-limit", "8GiB", "--ram-reserve", "512MiB", "--vram-limit", "2GiB", "--vram-reserve", "128MiB"]);
        Assert.Equal(0, result);
        Assert.NotNull(parsed);
        Assert.Equal("cpu", parsed.Backend);
        MemoryPlanCommand.Settings preview = new()
        {
            Modality = Modality.Vision, Width = 32, Height = 32,
            RamLimit = "8GiB", RamReserve = "512MiB", VramLimit = "2GiB", VramReserve = "128MiB",
        };
        Assert.Equal(preview.Estimate().Memory, parsed.Policy());
    }

    [Fact]
    public void EmbeddingPreviewHasNoImageOrTextDefaults()
    {
        MemoryPlanCommand.Settings plan = new() { Modality = Modality.Embedding, CpuFallback = "off" };
        Assert.Null(plan.Estimate().Text);
        Assert.Equal("off", plan.Estimate().Memory!.CpuFallback);
    }

    [Fact]
    public void Da3PreviewUsesSourceDimensionsAndBatchForViewsAndMatchesVisionRetention()
    {
        VisionCommand.Settings? run = null;
        MemoryPlanCommand.Settings? preview = null;
        CommandApp app = new();
        app.Configure(config =>
        {
            config.Settings.StrictParsing = true;
            config.AddDelegate<VisionCommand.Settings>("vision", (_, settings) => { run = settings; return 0; });
            config.AddDelegate<MemoryPlanCommand.Settings>("plan", (_, settings) => { preview = settings; return 0; });
        });
        string[] controls = ["--model", "da3-s", "--backend", "cpu", "--ram-limit", "8GiB",
            "--ram-reserve", "512MiB", "--vram-reserve", "1GiB", "--retention", "unload"];
        Assert.Equal(0, app.Run(["vision", "views", .. controls]));
        Assert.Equal(0, app.Run(["plan", "--modality", "vision", "--width", "144", "--height", "4", "--batch", "2", .. controls]));
        Assert.NotNull(run);
        Assert.NotNull(preview);
        MemoryEstimateRequest estimate = preview.Estimate();
        Assert.Equal((144, 4, 2), (estimate.Width, estimate.Height, estimate.Batch));
        Assert.Null(estimate.Frames);
        Assert.Null(estimate.Text);
        Assert.Equal(run.Policy(), estimate.Memory);
        Assert.Equal("unload", estimate.Memory!.Retention);
        Assert.Equal("512MiB", estimate.Memory.RamReserve);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Vision, Width = 144 }.Estimate());
    }

    [Fact]
    public void ImageEmbeddingReportsIndependentRamAndCommitPeaks()
    {
        HostMemoryFit host = new()
        {
            Verdict = HostMemoryVerdict.Infeasible, Reason = "test",
            Estimate = new() { Declared = true, MappedBytes = 288, OwnedBytes = 512, Parts = [] },
            ImageEmbedding = new ImageEmbeddingBudget(false, 518, 1374, "conversion", 800, 0, 128, 600, null, 512, 88),
        };
        string lines = string.Join("\n", MemoryPlanCommand.DescribeVision(host));
        Assert.Contains("518 × 518 image with 1374 tokens", lines);
        Assert.Contains("conversion requires 800 B", lines);
        Assert.Contains("Available RAM is 0 B", lines);
        Assert.Contains("Available commit is unknown", lines);
        MemoryFit fit = new() { Verdict = MemoryFitVerdict.Infeasible, Reason = host.Reason, EffectiveTier = VramTier.Auto, Host = host };
        JsonElement image = JsonSerializer.SerializeToElement(fit, MemoryJsonContext.Default.MemoryFit)
            .GetProperty("host").GetProperty("imageEmbedding");
        Assert.Equal(0, image.GetProperty("availableBytes").GetInt64());
        Assert.Equal(600, image.GetProperty("commitBytes").GetInt64());
        Assert.Equal(128, image.GetProperty("reserveBytes").GetInt64());
    }

    [Theory]
    [InlineData(true, 8, 2, "depth decoding")]
    [InlineData(false, 8, 12, "source-size preview")]
    public void VisionDetailsPreserveSeparatePhasesInVerboseAndJson(bool cached, int decoderMiB, int outputMiB, string phase)
    {
        const long mib = 1L << 20;
        long weights = cached ? 0 : 3 * mib;
        long workspace = Math.Max(decoderMiB, outputMiB) * mib;
        HostMemoryFit host = new()
        {
            Verdict = HostMemoryVerdict.Unknown, Reason = "Known minimum",
            Estimate = new HostMemoryEstimate { OwnedBytes = 3 * mib, MappedBytes = 128 * mib, Declared = false, Parts = [] },
            Load = new HostLoadBudget(cached, weights, null, weights, 0, mib) { PendingCommitBytes = 512 },
            Vision = new VisionWorkspaceBudget(2, 504, 14, 6 * mib, decoderMiB * mib, outputMiB * mib, workspace + weights),
        };
        string lines = string.Join("\n", MemoryPlanCommand.DescribeVision(host));
        Assert.Contains("2 views at 504 × 14", lines);
        Assert.Contains(cached ? "Cache reuse" : "Cold load", lines);
        Assert.Contains($"{phase} is {MemoryPlanCommand.Size(workspace + weights)}", lines);
        Assert.Contains($"simultaneous tensors {MemoryPlanCommand.Size(6 * mib)}", lines);
        Assert.Contains("Available RAM is unknown", lines);
        Assert.Contains("Available commit is 0 B", lines);
        Assert.Contains("512 B commit", lines);
        MemoryFit fit = new() { Verdict = MemoryFitVerdict.Unknown, Reason = host.Reason, EffectiveTier = VramTier.Auto, Host = host };
        JsonElement json = JsonSerializer.SerializeToElement(fit, MemoryJsonContext.Default.MemoryFit).GetProperty("host");
        Assert.Equal(cached, json.GetProperty("load").GetProperty("cached").GetBoolean());
        JsonElement vision = json.GetProperty("vision");
        Assert.Equal(phase, vision.GetProperty("phase").GetString());
        Assert.Equal(workspace, vision.GetProperty("workspaceBytes").GetInt64());
        Assert.Equal(workspace + weights, vision.GetProperty("requiredBytes").GetInt64());
    }
}
