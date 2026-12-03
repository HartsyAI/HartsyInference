using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The pre-sampling decode guard: a clip whose VAE decode cannot fit the device (the decoder's 3,324 MiB of weights plus 11 times the largest activation of the chunk the pipeline
/// picks) is refused with a plain message before any text encoding or sampling; a clip that fits, a backend that reports no memory and the CPU are left alone.</summary>
public sealed class MovieRollDecodeGuardTests
{
    private const long Mib = 1L << 20;
    private const long DecoderWeights = 3324 * Mib;   // the released VAE's decoder: 3,323.8 MiB (the file's 4,808.9 MiB less the encoder)

    private static string? Refusal(int width, int height, long totalMib)
    {
        HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        int latentHeight = height / 16, latentWidth = width / 16;
        long perFrame = vae.LargestActivationBytesPerLatentFrame(latentHeight, latentWidth);
        int chunk = vae.ChunkFramesFor(latentHeight, latentWidth, MovieRollPipeline.DecodeActivationBytes);
        return MovieRollPipeline.DecodeRefusal(DecoderWeights, perFrame, chunk, totalMib * Mib, width, height);
    }

    [Fact]
    public void TheDefaultClipAnd720pFitA24GbCard()
    {
        Assert.Null(Refusal(864, 480, 24_082));   // 3,324 + 11 x 810 MiB = 12,234 MiB
        Assert.Null(Refusal(1280, 720, 24_082));  // 3,324 + 11 x 1,800 MiB = 23,124 MiB
    }

    [Fact]
    public void A12GbCardDecodesTheDefaultClip()
    {
        Assert.Null(Refusal(864, 480, 12_288));   // 12,234 of 12,288 MiB
        Assert.Null(Refusal(480, 272, 12_288));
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
        // The example size it names fits: the largest 16:9 area at this card is about 1.1 megapixels (1280x720 and a little more).
        System.Text.RegularExpressions.Match example = System.Text.RegularExpressions.Regex.Match(message!, @"for example (\d+)x(\d+)");
        Assert.True(example.Success);
        Assert.Null(Refusal(int.Parse(example.Groups[1].Value), int.Parse(example.Groups[2].Value), 24_082));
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

        // A card of 12,288 MiB: a 1920x1088 decode (68 x 120 latent grid) is refused, the 864x480 one (30 x 54) is not.
        IBackend reported = ReportedVramBackend.Wrap(cpu, freeBytes: 11_000 * Mib, totalBytes: 12_288 * Mib, out _);
        using MovieRollPipeline pipeline = new(reported, dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0));
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => pipeline.RequireDecodeFits(68, 120));
        Assert.Contains("1920x1088", refused.Message);
        pipeline.RequireDecodeFits(30, 54);

        // The CPU backend reports no device memory: nothing to check.
        using MovieRollPipeline onCpu = new(cpu, dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0));
        onCpu.RequireDecodeFits(68, 120);
    }
}
