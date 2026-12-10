using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The pre-sampling decode guard: a clip whose VAE decode cannot fit the device (the decoder's 3,324 MiB of weights plus 16 times the largest activation of the chunk the pipeline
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
        // 640x384 is 3,324 + 16 x 480 = 11,004 of 12,288 MiB: it passes the arithmetic against the device total. On Windows the process gets about 8 GiB of such a card and the decode paged for
        // 1,262 s (measured), which the guard does not catch: there is no process-budget API to compare with.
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

        // The CPU backend reports no device memory: nothing to check.
        using MovieRollPipeline onCpu = new(cpu, dit, new HunyuanVideo15Vae(HunyuanVideo15VaeConfig.Default), MovieRollSchedule.Base(4, 2, 5.0));
        onCpu.RequireDecodeFits(68, 120);
    }
}
