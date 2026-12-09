using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>MiniMax-H3 long-form chain correctness: context validation at plan time, driven-chain refusals, the end
/// frame, segment seeds, and an audio track with no carried gap. All CPU; the segment generator is a fake.</summary>
public sealed class MiniMaxH3ChainTests
{
    private const int AudioRate = 32_000;
    private const int SamplesPerRow = 800;
    private const int MaxDeficitSamples = 267;
    private static readonly int[] NoDeficitLimits = [124, 141, 345];
    private static readonly int[] PolicyLimits = [124, 141, 158, 345, 362];
    private static readonly int[] PolicyContexts = [39, 90];

    [Theory]
    [InlineData(39, true)]
    [InlineData(90, true)]
    [InlineData(141, true)]
    [InlineData(56, false)]
    [InlineData(73, false)]
    [InlineData(40, false)]
    [InlineData(4, false)]
    public void ContextGridNeedsWholeTokensAndWholeAudioRows(int context, bool valid)
    {
        string? issue = MiniMaxH3ChainPlanner.ValidateContextGrid(context);
        Assert.Equal(valid, issue is null);
        if (!valid)
        {
            Assert.Contains("39, 90, 141", issue);
            Assert.Throws<ArgumentOutOfRangeException>(() => MiniMaxH3ChainPlanner.Plan(400, context, 124));
        }
    }

    [Theory]
    [InlineData(90, 124, true)]
    [InlineData(141, 362, true)]
    [InlineData(141, 158, false)]
    [InlineData(141, 124, false)]
    [InlineData(39, 73, true)]
    [InlineData(39, 72, false)]
    [InlineData(39, 56, false)]
    [InlineData(39, 21, false)]
    public void ContextMustFitTheEffectiveSegment(int context, int segmentLimit, bool valid)
    {
        string? issue = MiniMaxH3ChainPlanner.ValidateContextFitsSegment(context, segmentLimit);
        Assert.Equal(valid, issue is null);
        if (valid)
        {
            Assert.NotEmpty(MiniMaxH3ChainPlanner.Plan(1000, context, segmentLimit));
        }
        else
        {
            Assert.Contains("39, 90, 141", issue);
            Assert.Throws<ArgumentOutOfRangeException>(() => MiniMaxH3ChainPlanner.Plan(1000, context, segmentLimit));
        }
    }

    [Theory]
    [InlineData(124, 124)]
    [InlineData(141, 141)]
    [InlineData(158, 141)]
    [InlineData(345, 345)]
    [InlineData(362, 345)]
    [InlineData(22, 22)]
    [InlineData(56, 39)]
    [InlineData(72, 39)]
    [InlineData(73, 73)]
    [InlineData(130, 124)]
    [InlineData(160, 141)]
    [InlineData(170, 141)]
    public void EffectiveSegmentIsTheLongestNoDeficitGridLength(int segmentLimit, int expected)
    {
        Assert.Equal(expected, MiniMaxH3ChainPlanner.EffectiveSegmentFrames(segmentLimit));
    }

    [Fact]
    public void ResolverAndPlannerAgreeOnEveryContextAndLimit()
    {
        int[] limits = [10, 21, 22, 39, 56, 72, 73, 107, 124, 130, 141, 158, 160, 170, 345, 362];
        for (int context = 0; context <= 400; context++)
        {
            foreach (int limit in limits)
            {
                VideoRequest request = new VideoRequest
                {
                    Prompt = "x",
                    ChainTotalFrames = limit + 500,
                    ChainContextFrames = context,
                };
                List<VideoPlanIssue> issues = [];
                VideoProfileResolver.ValidateChain(request, issues);
                VideoProfileResolver.ValidateChainFitsSegment(request, Settings(limit), issues);
                bool plannerAccepts = true;
                try
                {
                    MiniMaxH3ChainPlanner.Plan(limit + 500, context, limit);
                }
                catch (ArgumentOutOfRangeException)
                {
                    plannerAccepts = false;
                }
                Assert.True(plannerAccepts == (issues.Count == 0),
                    $"context {context}, limit {limit}: planner {plannerAccepts}, resolver issues {issues.Count}.");
            }
        }
    }

    [Theory]
    [InlineData(141, 124, null, "video.chain.context_too_long")]
    [InlineData(56, 124, null, "video.chain.context_off_grid")]
    [InlineData(73, 124, null, "video.chain.context_off_grid")]
    [InlineData(39, 56, null, "video.chain.segment_too_short")]
    [InlineData(141, 362, null, null)]
    public void ResolverChecksTheContextOnlyWhenTheRequestChains(int context, int frames, string? singleCode,
        string? chainedCode)
    {
        foreach ((int total, string? expected) in new[] { (frames, singleCode), (frames + 300, chainedCode) })
        {
            VideoRequest request = new VideoRequest { Prompt = "x", ChainTotalFrames = total, ChainContextFrames = context };
            List<VideoPlanIssue> issues = [];
            VideoProfileResolver.ValidateChain(request, issues);
            VideoProfileResolver.ValidateChainFitsSegment(request, Settings(frames), issues);
            if (expected is null)
            {
                Assert.Empty(issues);
            }
            else
            {
                Assert.Equal(expected, Assert.Single(issues).Code);
            }
        }
    }

    [Theory]
    [InlineData("start-trim")]
    [InlineData("boomerang")]
    [InlineData("fps")]
    [InlineData("mask")]
    public void DrivenChainRefusesWhatBreaksLipSyncOrReplacesTheCallerMask(string edit)
    {
        VideoRequest driven = DrivenRequest();
        VideoRequest request = edit switch
        {
            "start-trim" => driven with { TrimVideoStartFrames = 3 },
            "boomerang" => driven with { VideoBoomerang = true },
            "fps" => driven with { Fps = 30 },
            _ => driven with
            {
                AudioDenoiseMask = new AudioDenoiseMask { Values = [1f], Rate = 40, Source = driven.VideoAudioReference },
            },
        };
        int generated = 0;
        Assert.Throws<ArgumentException>(() => MiniMaxH3RecipePipeline.RunChain(request,
            MiniMaxH3ChainPlanner.Plan(400, 39, 124), 1, AudioRate,
            (segmentRequest, segment) =>
            {
                generated++;
                return FakeSegment(segmentRequest, segment, signal: 0.5f);
            },
            CancellationToken.None));
        Assert.Equal(0, generated);
    }

    [Fact]
    public void DrivenChainAcceptsAnEndTrimAndUndrivenChainsAreUntouched()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(400, 39, 124);
        int generated = 0;
        VideoGenerationResult result = MiniMaxH3RecipePipeline.RunChain(
            DrivenRequest() with { TrimVideoEndFrames = 5, Fps = 24 }, plan, 1, AudioRate,
            (segmentRequest, segment) =>
            {
                generated++;
                return FakeSegment(segmentRequest, segment, signal: 0.5f);
            },
            CancellationToken.None);
        Assert.Equal(plan.Count, generated);
        Assert.Equal(MiniMaxH3ChainPlanner.TotalFrames(plan) - 5, result.Frames.Count);
        MiniMaxH3RecipePipeline.RejectDrivingAudioConflicts(
            new VideoRequest { Prompt = "x", TrimVideoStartFrames = 3, VideoBoomerang = true });
    }

    [Fact]
    public void EndFrameIsPinnedOnTheFinalSegmentAndDeliveredLast()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(400, 39, 124);
        Assert.True(plan.Count >= 3);
        byte[] endRgb = [7, 7, 7];
        byte[] initRgb = [9, 9, 9];
        VideoRequest request = new VideoRequest
        {
            Prompt = "x",
            InitImage = new ImageData { Rgb = initRgb, Width = 1, Height = 1 },
            VideoEndFrame = new ImageData { Rgb = endRgb, Width = 1, Height = 1 },
        };
        List<VideoRequest> seen = [];
        VideoGenerationResult result = MiniMaxH3RecipePipeline.RunChain(request, plan, 11, 0,
            (segmentRequest, segment) =>
            {
                seen.Add(segmentRequest);
                return FakeSegment(segmentRequest, segment, signal: 0.5f);
            },
            CancellationToken.None);

        Assert.Equal(plan.Count, seen.Count);
        for (int i = 0; i < seen.Count; i++)
        {
            bool final = i == seen.Count - 1;
            Assert.Equal(final, seen[i].VideoEndFrame is not null);
            Assert.Equal(i == 0, seen[i].InitImage is not null);
        }
        Assert.Equal(MiniMaxH3ChainPlanner.TotalFrames(plan), result.Frames.Count);
        Assert.Equal(endRgb, result.Frames[^1].Rgb);

        // The pipeline anchors the end frame at the segment's last frame, inside its new frames, and nowhere else.
        for (int i = 0; i < seen.Count; i++)
        {
            MiniMaxH3ChainPlanner.Segment segment = plan[i];
            int[] anchors = [.. MiniMaxH3RecipePipeline.PrepareGuides(seen[i], 1, 1, segment.FrameCount,
                CancellationToken.None).Select(static guide => guide.FrameIndex)];
            int[] expected = i == 0 ? [0] : i == seen.Count - 1 ? [segment.FrameCount - 1] : [];
            Assert.Equal(expected, anchors);
        }
        Assert.True(plan[^1].FrameCount - 1 >= plan[^1].ContextFrames);
        Assert.NotNull(seen[^1].VideoDenoiseMask);
    }

    [Fact]
    public void OnlyAChainWhoseSegmentsEncodeJustTheCarryMayKeepTheDit()
    {
        ImageData image = new ImageData { Rgb = [1, 2, 3], Width = 1, Height = 1 };
        AudioClip clip = new AudioClip { Data = AudioClipCodec.EncodeWav(Ramp(100), null, AudioRate), Format = "wav" };
        Assert.True(MiniMaxH3RecipePipeline.ChainKeepsDit(new VideoRequest { Prompt = "x" }));
        Assert.True(MiniMaxH3RecipePipeline.ChainKeepsDit(DrivenRequest() with { InitImage = image, VideoEndFrame = image }));
        Assert.True(MiniMaxH3RecipePipeline.ChainKeepsDit(new VideoRequest { Prompt = "x", ReferenceImages = [] }));
        Assert.False(MiniMaxH3RecipePipeline.ChainKeepsDit(new VideoRequest { Prompt = "x", ReferenceImages = [image] }));
        Assert.False(MiniMaxH3RecipePipeline.ChainKeepsDit(new VideoRequest { Prompt = "x", ReferenceAudios = [clip] }));
    }

    [Fact]
    public void ChainPlanLogNamesSegmentsCarryAndEndFrameLanding()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(107, 39, 73);
        Assert.Equal("Long-form chain: 107 frames as 2 segment(s) of up to 73f [73, 73] with a 39-frame carry; "
            + "end frame on segment 1 at frame 72 (output frame 106).",
            MiniMaxH3RecipePipeline.DescribeChainPlan(plan, 73, hasEndFrame: true));
        Assert.EndsWith("39-frame carry.", MiniMaxH3RecipePipeline.DescribeChainPlan(plan, 73, hasEndFrame: false));
    }

    [Fact]
    public void SegmentSeedsStayNonNegativeAndDistinctAcrossTheIntWrap()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(400, 39, 124);
        Assert.Equal(5, plan.Count);
        List<long> seeds = [];
        MiniMaxH3RecipePipeline.RunChain(new VideoRequest { Prompt = "x" }, plan, int.MaxValue - 1, 0,
            (segmentRequest, segment) =>
            {
                seeds.Add(segmentRequest.Seed);
                return FakeSegment(segmentRequest, segment, signal: 0.5f);
            },
            CancellationToken.None);

        Assert.Equal(new long[] { 2147483646, 2147483647, 0, 1, 2 }, seeds);
        Assert.All(seeds, seed => Assert.NotNull(RecipeRequestMapper.MapSeed(seed)));
        Assert.Equal(seeds.Count, seeds.Distinct().Count());
    }

    [Fact]
    public void NoNonFinalSegmentHasAnAudioDeficit()
    {
        foreach (int limit in PolicyLimits)
        {
            foreach (int context in PolicyContexts)
            {
                for (int target = 5; target <= 2000; target++)
                {
                    IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(target, context, limit);
                    for (int i = 0; i < plan.Count - 1; i++)
                    {
                        Assert.False(MiniMaxH3ChainPlanner.HasAudioDeficit(plan[i].FrameCount),
                            $"target {target}, context {context}, limit {limit}: segment {i} is {plan[i].FrameCount}f.");
                    }
                    Assert.All(plan, segment => Assert.True(segment.FrameCount <= limit));
                    Assert.True(MiniMaxH3ChainPlanner.TotalFrames(plan) >= target);
                }
            }
        }
    }

    [Fact]
    public void NoDeficitLimitsPlanExactlyAsBefore()
    {
        foreach (int limit in NoDeficitLimits)
        {
            foreach (int context in PolicyContexts)
            {
                for (int target = 5; target <= 2000; target++)
                {
                    IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(target, context, limit);
                    Assert.Equal(LegacyPlan(target, context, limit), plan);
                }
            }
        }
    }

    [Theory]
    [InlineData(400, 39, 158, new[] { 158, 158, 158, 56 }, new[] { 141, 141, 141, 107 }, 413, 413)]
    [InlineData(1000, 39, 362, new[] { 362, 362, 362 }, new[] { 345, 345, 345, 90 }, 1008, 1008)]
    public void DeficitLimitsPlanAgainstTheOldPlan(int target, int context, int limit, int[] oldFrames, int[] newFrames,
        int oldTotal, int newTotal)
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> legacy = LegacyPlan(target, context, limit);
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(target, context, limit);
        Assert.Equal(oldFrames, legacy.Select(static segment => segment.FrameCount));
        Assert.Equal(newFrames, plan.Select(static segment => segment.FrameCount));
        Assert.Equal(oldTotal, MiniMaxH3ChainPlanner.TotalFrames(legacy));
        Assert.Equal(newTotal, MiniMaxH3ChainPlanner.TotalFrames(plan));
    }

    [Fact]
    public void AssembledTrackHasNoGapExceptAShortFinalSegmentsEnd()
    {
        int[] targets = [130, 250, 400, 777, 1000, 1500];
        foreach (int limit in PolicyLimits)
        {
            foreach (int context in PolicyContexts)
            {
                foreach (int target in targets)
                {
                    IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(target, context, limit);
                    List<float[]> assembled = [];
                    int sampleRate = 0;
                    for (int i = 0; i < plan.Count; i++)
                    {
                        MiniMaxH3RecipePipeline.AppendSegmentAudio(assembled, ref sampleRate,
                            DecodedAudio(plan[i].FrameCount, 0.5f), plan[i], i == plan.Count - 1);
                    }
                    int allowed = MiniMaxH3ChainPlanner.HasAudioDeficit(plan[^1].FrameCount) ? MaxDeficitSamples : 0;
                    foreach (float[] channel in assembled)
                    {
                        int firstZero = Array.IndexOf(channel, 0f);
                        int zeros = firstZero < 0 ? 0 : channel.Length - firstZero;
                        Assert.True(zeros <= allowed,
                            $"target {target}, context {context}, limit {limit}: {zeros} silent samples at "
                            + $"{firstZero} of {channel.Length}.");
                        Assert.All(channel.AsSpan(firstZero < 0 ? channel.Length : firstZero).ToArray(),
                            sample => Assert.Equal(0f, sample));
                    }
                }
            }
        }
    }

    [Fact]
    public void ChainRunCarriesACoveredAudioTailIntoEverySegment()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(1000, 39, 362);
        List<VideoRequest> seen = [];
        VideoGenerationResult result = MiniMaxH3RecipePipeline.RunChain(new VideoRequest { Prompt = "x" }, plan, 3, 0,
            (segmentRequest, segment) =>
            {
                seen.Add(segmentRequest);
                return FakeSegment(segmentRequest, segment, signal: 0.5f);
            },
            CancellationToken.None);

        for (int i = 1; i < seen.Count; i++)
        {
            AudioBuffer tail = AudioClipCodec.DecodeNative(seen[i].AudioDenoiseMask!.Source);
            Assert.All(tail.Channels, channel => Assert.DoesNotContain(0f, channel));
        }
        Assert.NotNull(result.Audio);
    }

    [Fact]
    public void ShortNonFinalSegmentAudioIsABrokenInvariant()
    {
        MiniMaxH3ChainPlanner.Segment segment = new MiniMaxH3ChainPlanner.Segment(0, 158, 0, 0, 0);
        List<float[]> assembled = [];
        int sampleRate = 0;
        Assert.Throws<InvalidOperationException>(() => MiniMaxH3RecipePipeline.AppendSegmentAudio(
            assembled, ref sampleRate, DecodedAudio(158, 0.5f), segment, isFinal: false));
        Assert.Throws<InvalidOperationException>(() =>
            MiniMaxH3RecipePipeline.TailAudio([new float[100], new float[100]], AudioRate, 39));
    }

    [Fact]
    public void DrivingSliceIsTakenAtTheEncoderRateWithoutAnIntermediateRate()
    {
        float[] left = Ramp(3 * AudioRate);
        AudioClip track = new AudioClip { Data = AudioClipCodec.EncodeWav(left, left, AudioRate), Format = "wav" };
        AudioBuffer source = AudioClipCodec.DecodeNative(track);

        AudioBuffer slice = AudioClipCodec.DecodeNative(
            MiniMaxH3RecipePipeline.SliceDrivingAudio(track, startFrame: 24, frameCount: 48, AudioRate));

        Assert.Equal(AudioRate, slice.SampleRate);
        Assert.Equal(2 * AudioRate, slice.FrameCount);
        Assert.Equal(source.Channels[0][AudioRate..(3 * AudioRate)], slice.Channels[0]);
    }

    [Fact]
    public void DrivingSliceZeroFillsOnlyPastTheTracksOwnEnd()
    {
        float[] left = Ramp(40_000);
        AudioClip track = new AudioClip { Data = AudioClipCodec.EncodeWav(left, left, AudioRate), Format = "wav" };

        AudioBuffer slice = AudioClipCodec.DecodeNative(
            MiniMaxH3RecipePipeline.SliceDrivingAudio(track, startFrame: 0, frameCount: 48, AudioRate));

        Assert.Equal(2 * AudioRate, slice.FrameCount);
        Assert.DoesNotContain(0f, slice.Channels[0][..40_000]);
        Assert.All(slice.Channels[0][40_000..], sample => Assert.Equal(0f, sample));
    }

    /// <summary>Today's planner loop, frozen: every non-final segment takes the snapped limit.</summary>
    private static IReadOnlyList<MiniMaxH3ChainPlanner.Segment> LegacyPlan(int target, int context, int limit)
    {
        int capped = MiniMaxH3Geometry.SnapFrameCountDown(limit);
        List<MiniMaxH3ChainPlanner.Segment> segments = [];
        int first = Math.Min(MiniMaxH3Geometry.AlignFrameCount(target), capped);
        segments.Add(new MiniMaxH3ChainPlanner.Segment(0, first, 0, 0, 0));
        int produced = first;
        while (produced < target)
        {
            int wanted = MiniMaxH3Geometry.AlignFrameCount(target - produced + context);
            int frameCount = Math.Min(wanted, capped);
            segments.Add(new MiniMaxH3ChainPlanner.Segment(segments.Count, frameCount, context,
                MiniMaxH3Geometry.VideoLatentFrames(context), MiniMaxH3Geometry.AudioLatentFrames(context)));
            produced += frameCount - context;
        }
        return segments;
    }

    /// <summary>What the pipeline returns for one segment: 1x1 frames, the end frame (when pinned) as the last one,
    /// and a constant soundtrack of exactly the decoder's length (800 samples per audio row).</summary>
    private static VideoGenerationResult FakeSegment(VideoRequest request, MiniMaxH3ChainPlanner.Segment segment,
        float signal)
    {
        List<VideoFrame> frames = new List<VideoFrame>(segment.FrameCount);
        for (int i = 0; i < segment.FrameCount; i++)
        {
            byte[] rgb = i == segment.FrameCount - 1 && request.VideoEndFrame is { } end
                ? end.Rgb
                : [(byte)segment.Index, (byte)(i & 0xFF), (byte)(i >> 8)];
            frames.Add(new VideoFrame { Rgb = rgb, Width = 1, Height = 1, Index = i });
        }
        return new VideoGenerationResult { Frames = frames, Audio = DecodedAudio(segment.FrameCount, signal) };
    }

    private static AudioBuffer DecodedAudio(int frames, float signal)
    {
        int samples = MiniMaxH3Geometry.AudioLatentFrames(frames) * SamplesPerRow;
        float[] left = new float[samples];
        float[] right = new float[samples];
        Array.Fill(left, signal);
        Array.Fill(right, signal);
        return new AudioBuffer { Channels = [left, right], SampleRate = AudioRate };
    }

    /// <summary>Non-zero samples that survive a 16-bit WAV round trip exactly.</summary>
    private static float[] Ramp(int count)
    {
        float[] samples = new float[count];
        for (int i = 0; i < count; i++)
        {
            samples[i] = (i % 1000 + 1) / 32767f;
        }
        return samples;
    }

    private static VideoRequest DrivenRequest() => new VideoRequest
    {
        Prompt = "x",
        VideoAudioReference = new AudioClip { Data = AudioClipCodec.EncodeWav(Ramp(100), null, AudioRate), Format = "wav" },
    };

    private static VideoEffectiveSettings Settings(int frames) => new VideoEffectiveSettings
    {
        Width = 512,
        Height = 288,
        Frames = frames,
        Fps = 24,
        Steps = 1,
        CfgScale = 1f,
        Seed = 0,
        ReferenceSizing = VideoReferenceSizing.Native,
        LockedFields = VideoLockedFields.None,
    };
}
