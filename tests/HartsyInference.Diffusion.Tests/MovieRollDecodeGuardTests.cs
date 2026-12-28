using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Decode admission before the sampler and after draining it, including automatic chunk limits.</summary>
public sealed class MovieRollDecodeGuardTests
{
    private const long Mib = 1L << 20;
    private const long DecoderWeights = 3324 * Mib;   // the released VAE's decoder: 3,323.8 MiB (the file's 4,808.9 MiB less the encoder)

    private static string? Refusal(int width, int height, long totalMib)
    {
        using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        return MovieRollDecodePlan.Refusal(vae, DecoderWeights, height / 16, width / 16, 1, totalMib * Mib, 0);
    }

    [Fact]
    public void TheDefaultClipFitsA24GbCardAnd720pDoesNot()
    {
        Assert.Null(Refusal(864, 480, 24_082));   // 3,324 + 16 x 810 MiB = 16,284 MiB
        // 3,324 + 16 x 1,800 MiB = 32,124 MiB: past a 24 GB card by the measured pool-used peak (14.2 to 16.1 times the largest activation), so this pipeline does not decode 720p on 24 GB.
        string? message = Refusal(1280, 720, 24_082);
        Assert.NotNull(message);
        Assert.Contains("1280x720", message);
        Assert.Contains("32124 MiB", message);
    }

    [Fact]
    public void A12GbCardDecodes480pButNotTheDefaultClip()
    {
        Assert.Null(Refusal(480, 272, 12_288));   // 3,324 + 16 x 255 = 7,404 MiB
        Assert.NotNull(Refusal(864, 480, 12_288)); // 16,284 MiB
        // This is a check against total capacity. Available VRAM is checked again after sampling.
        Assert.Null(Refusal(640, 384, 12_288));
    }

    [Fact]
    public void FullHdIsRefusedWithTheSizeLimitAndASmallerSize()
    {
        string? message = Refusal(1920, 1088, 24_082);

        Assert.NotNull(message);
        Assert.Contains("1920x1088", message);
        Assert.Contains("24082 MiB", message);
        Assert.Contains("megapixels", message);
        Assert.Contains("Request a smaller size", message);
        // The example size it names fits.
        System.Text.RegularExpressions.Match example = System.Text.RegularExpressions.Regex.Match(message!, @"for example (\d+)x(\d+)");
        Assert.True(example.Success);
        Assert.Null(Refusal(int.Parse(example.Groups[1].Value), int.Parse(example.Groups[2].Value), 24_082));
    }

    [Fact]
    public void AShorterChunkCanSaveAClipWithoutChangingItsDimensions()
    {
        MovieRollDecodePlan plan = new(DecoderWeights, 512 * Mib, 8, 10, 2 * Mib, Mib);
        long room = DecoderWeights + 1027 * Mib;
        Assert.Equal(2, plan.Chunk(room));
        Assert.Equal(1, plan.Chunk(room - 1));
        Assert.Equal(0, plan.Chunk(room - 512 * Mib - 1));
        Assert.Equal(0, plan.Chunk(0));
    }

    [Fact]
    public void AWholeDecodeDoesNotPayForASeparateStreamingDestination()
    {
        MovieRollDecodePlan plan = new(0, 16 * Mib, 3, 3, 18 * Mib, Mib);
        long room = 48 * Mib;
        Assert.Equal(3, plan.Chunk(room));
        Assert.Equal(1, plan.Chunk(room - 1));
        Assert.Equal(1, (plan with { Preferred = 1 }).Chunk(room));
        Assert.Equal(0, (plan with { Frames = 1, Preferred = 1 }).Chunk(16 * Mib - 1));
        Assert.Equal(3, (plan with { Destination = 64 * Mib }).Chunk(room));
        Assert.Equal(0, (plan with { Destination = 64 * Mib }).Chunk(room - 1));
    }

    [Theory]
    [InlineData(513, 2049, false)]
    [InlineData(1025, 4097, true)]
    public void FinalVisibleKeysAndValuesCoexistWithTheirHistoryAndFullOutput(int frames, int outputFrames, bool attentionPeaks)
    {
        using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        MovieRollDecodePlan plan = MovieRollDecodePlan.For(vae, DecoderWeights, 17, 30, frames);
        Assert.Equal((long)outputFrames * 272 * 480 * 3 * sizeof(float), plan.Destination);
        Assert.Equal(2L * 1024 * 17 * 30 * frames * sizeof(float), plan.History);
        // Two mid convolutions plus seven at each level, including seven full-resolution F32 tails.
        long tails = 2L * 17 * 30 * sizeof(float) * (2 * 1024 + 7 * (1024 + 4 * 1024 + 16 * 512 + 64 * 256 + 256 * 128));
        Assert.Equal(tails, plan.LateTails);
        long attention = plan.History + tails + 10L * 1024 * 17 * 30 * sizeof(float);
        long minimum = DecoderWeights + plan.Destination + plan.History + (attentionPeaks ? attention : 4080 * Mib);
        Assert.Equal(minimum, plan.MinimumBytes);
        Assert.Equal(1, plan.Chunk(minimum));
        Assert.Equal(0, plan.Chunk(minimum - 1));
        if (attentionPeaks) Assert.Equal(0, plan.Chunk(minimum - tails));
    }

    [Fact]
    public void PreflightAccountsForEmittedFramesAndHeadroomBeforeSampling()
    {
        using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        MovieRollSamplerOptions options = new() { FirstChunkFrames = 5, ChunkFrames = 4, NumChunks = 3, TailChunkFrames = 20 };
        Assert.Equal(13, options.OutputLatentFrames);
        Assert.Equal(12, (options with { FirstChunkFrames = 0 }).OutputLatentFrames);
        long minimum = MovieRollDecodePlan.For(vae, DecoderWeights, 17, 30, 13).MinimumBytes;
        Assert.True(minimum > 7404 * Mib);
        Assert.Null(MovieRollDecodePlan.Refusal(vae, DecoderWeights, 17, 30, 13, minimum + Mib, Mib));
        Assert.NotNull(MovieRollDecodePlan.Refusal(vae, DecoderWeights, 17, 30, 13, minimum + Mib - 1, Mib));
        Assert.NotNull(MovieRollDecodePlan.Refusal(vae, DecoderWeights, 17, 30, 13, 12288 * Mib, 5120 * Mib));
    }

    [Fact]
    public void FreshAvailableMemoryCountsReusablePoolOnceAndDistinguishesZeroFromUnknown()
    {
        MovieRollDecodePlan plan = new(1024, 512, 3, 4, 128, 128);
        DeviceMemoryUsage usage = new(1536, 4096, 768, 256, 0, 0);
        int? Live(DeviceMemoryUsage reading, long reserve) =>
            MovieRollDecodePlan.LiveRoom(reading, reserve) is long room ? plan.RequireChunk(room, "cuda:1") : null;
        Assert.Equal(1, Live(usage, 256));
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => Live(usage, 257));
        Assert.Equal(1792, refusal.RequestedBytes);
        Assert.Equal(1791, refusal.AvailableBytes);
        Assert.True(refusal.RetryCannotHelp && refusal.IsAdmissionRefusal);
        Assert.Contains("cuda:1", refusal.Message);
        Assert.Throws<OutOfVramException>(() => Live(usage with { FreeBytes = 0 }, 0));
        foreach (DeviceMemoryUsage missing in new[] { usage with { FreeBytes = -1 }, usage with { TotalBytes = 0 } })
        {
            Assert.Null(Live(missing, 0));
            Assert.Throws<NotSupportedException>(() => MovieRollDecodePlan.LiveRoom(missing, 0, limit: 100));
            NotSupportedException refusalUnknown = Assert.Throws<NotSupportedException>(() => Live(missing, 1));
            Assert.Contains("cannot verify", refusalUnknown.Message);
        }
    }

    [Theory]
    [InlineData(3323)]
    [InlineData(3324)]
    [InlineData(3325)]
    public void DoNotSuggestAResolutionWhenEvenTheSmallestGridCannotFit(int totalMib)
    {
        string message = Assert.IsType<string>(Refusal(480, 272, totalMib));
        Assert.Contains("deficit", message);
        Assert.DoesNotContain("for example", message);
        Assert.NotNull(Refusal(16, 16, totalMib));
    }

    [Fact]
    public void ADeviceThatReportsNoMemoryIsNotChecked()
    {
        Assert.Null(Refusal(1920, 1088, 0));
    }

    [Fact]
    public void ThePipelineRefusesBeforeAnyWorkOnAReportedSmallCardAndLeavesTheCpuAlone()
    {
        HunyuanVideo15Config tiny = new() { NumBlocks = 2, HiddenSize = 32, NumHeads = 2, LatentChannels = 4, TextDim = 24, ByT5Dim = 16, RopeAxesDim = [4, 6, 6] };
        using CpuBackend cpu = new();
        using HunyuanVideo15Dit dit = new(tiny);

        // A card of 12,288 MiB: a 1920x1088 decode (68 x 120 latent grid) is refused, the 480x272 one (17 x 30) is not.
        IBackend reported = ReportedVramBackend.Wrap(cpu, freeBytes: 11_000 * Mib, totalBytes: 12_288 * Mib, out _);
        using MovieRollPipeline pipeline = new(reported, dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0));
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => pipeline.RequireDecodeFits(68, 120));
        Assert.Contains("1920x1088", refused.Message);
        pipeline.RequireDecodeFits(17, 30);
        VramPolicyRegistry.Set(reported, VramPolicyRegistry.Resolve(reported) with { HeadroomBytes = 8208 * Mib });
        pipeline.RequireDecodeFits(17, 30);
        MovieRollSamplerOptions options = new() { ChunkFrames = 4, NumChunks = 1 };
        Assert.Throws<NotSupportedException>(() => pipeline.RequireDecodeFits(17, 30, options));
        VramPolicyRegistry.Clear(reported);
        OutOfVramException capped = Assert.Throws<OutOfVramException>(
            () => pipeline.RequireDecodeFits(17, 30, options with { DecodeLimitBytes = 4080 * Mib }));
        Assert.True(capped.RequestedBytes > 4080 * Mib);
        Assert.Equal(4080 * Mib, capped.AvailableBytes);

        // The CPU backend reports no device memory: nothing to check.
        using MovieRollPipeline onCpu = new(cpu, dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0));
        onCpu.RequireDecodeFits(68, 120);
        ArgumentException tooLarge = Assert.Throws<ArgumentException>(
            () => onCpu.RequireDecodeFits(68, 120, options with { NumChunks = 9 }));
        Assert.Contains("indexable limit", tooLarge.Message);
    }
}
