using System.Reflection;
using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary><c>numerics.h3ChainCarryLatents</c> on the tiny MiniMax-H3 recipe: off by default and then bit-identical to main; on,
/// a later segment's head is the previous segment's own last latent frames, so neither the carried tail's VAE encode nor the
/// encoder's upload runs, and every tensor is still released on every exit.</summary>
/// <remarks>Non-parallel: the tensor probe and the knob store are process-wide seams.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3ChainCarryLatentsTests(ITestOutputHelper output)
{
    /// <summary>The shortest chain the planner accepts: two 73-frame segments over a 39-frame carry (three with 141).</summary>
    private const int Size = 64, SegmentFrames = 73, TwoSegments = 107, ThreeSegments = 141, Context = 39;

    /// <summary>Tensor events of the two-segment chain on main (<c>00c35f682</c>), recorded before this change.</summary>
    private const int MainTwoSegmentEvents = 11160;

    /// <summary>Each later segment's head is bit for bit the previous segment's final video latent, last 12 latent frames
    /// (rows <c>[10 * frameRows, 22 * frameRows)</c> of 22): read from the <c>diagnostics.h3Dump</c> file of that latent, which
    /// still holds the previous segment's when the next segment's head is prepared.</summary>
    [Fact]
    public void EachHeadIsThePreviousSegmentsFinalLatentTail()
    {
        string dir = Path.Combine(Path.GetTempPath(), "h3-carry-" + Guid.NewGuid().ToString("N"));
        int latentT = MiniMaxH3Geometry.VideoLatentFrames(SegmentFrames);
        int carried = MiniMaxH3Geometry.VideoLatentFrames(Context);
        List<(float[] Head, float[] Expected)> pairs = [];
        try
        {
            using CpuBackend backend = new();
            using MiniMaxH3TinyVideoEncoder encoder = new();
            using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder,
                chainCarryLatents: true, videoSourceSink: rows =>
                {
                    float[] previous = ReadFloats(Path.Combine(dir, "video_latent_final.bin"));
                    int perFrame = previous.Length / latentT;
                    pairs.Add((ReadRows(rows), previous[((latentT - carried) * perFrame)..]));
                });
            using (KnobProfile.Create("h3-carry-dump").With(EngineKnobs.H3Dump, dir).Push())
            {
                Generate(recipe, ThreeSegments, CancellationToken.None);
            }
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }

        Assert.Equal(2, pairs.Count);
        foreach ((float[] head, float[] expected) in pairs)
        {
            Assert.Equal(expected.Length, head.Length);
            Assert.Equal(expected, head);
        }
    }

    private static float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, values.Length * sizeof(float));
        return values;
    }

    /// <summary>The knob is off by default, and a chain left at the default makes the same frames and the same tensors as
    /// one with the carry forced off. The printed hash is compared against main's by hand (see the PR): a pinned CPU hash
    /// would break on another machine's SIMD path.</summary>
    [Fact]
    public void ByDefaultTheCarryIsOffAndTheChainIsMainsBitForBit()
    {
        Assert.False(EngineKnobs.H3ChainCarryLatents.Value);
        ChainRun byDefault = RunChain(carry: null, TwoSegments);
        ChainRun off = RunChain(carry: false, TwoSegments);
        string sha = Convert.ToHexString(SHA256.HashData(byDefault.Frames));
        output.WriteLine($"default sha256 {sha}, {byDefault.Events} tensor events; forced off {off.Events}");

        Assert.Equal(off.Frames, byDefault.Frames);
        Assert.Equal(off.Events, byDefault.Events);
        // Recorded by this request at the pin 00c35f682 (main) before this change. The tensor-event count does not depend on
        // the SIMD path, so any allocation added to the default path fails here.
        Assert.Equal(MainTwoSegmentEvents, byDefault.Events);
        // Off, the head is the encode of the decoded tail: one encoder upload, three 17-frame chunks.
        Assert.Contains("video encoder upload", byDefault.Lines[3]);
        Assert.Contains("video encode chunk", byDefault.Lines[3]);
        Assert.Equal(1, byDefault.EncoderPreloads);
    }

    /// <summary>On, the second segment's preparation encodes no video and uploads no video encoder, its head rows are the
    /// first segment's last 12 latent frames, and the chain still delivers every frame at the requested size.</summary>
    [Fact]
    public void WithTheCarryOnTheTailIsNotEncodedAndTheEncoderIsNotUploaded()
    {
        ChainRun on = RunChain(carry: true, TwoSegments);
        foreach (string line in on.Lines)
        {
            output.WriteLine(line);
        }

        AssertCarriedChain(on, TwoSegments);
        Assert.Equal(5, on.Lines.Count);
        Assert.StartsWith("[MiniMaxH3] stages segment 2/2 prep:", on.Lines[3]);
        Assert.DoesNotContain("video encode", on.Lines[3]);
        Assert.DoesNotContain("video encoder", on.Lines[3]);
        Assert.Contains("video carried latents", on.Lines[3]);
        Assert.Contains("video head from 12 carried latent frame(s), no encode", on.Lines[3]);
    }

    /// <summary>The seam against the re-encode path, reported and not bounded (the tiny VAE's weights are random, so the encode of
    /// a decode is nowhere near the identity): the relative L2 between the two heads' latent rows, per latent frame, and each
    /// arm's pixel step at the seam against the clip's median adjacent-frame step.</summary>
    [Fact]
    public void TheSeamAgainstTheReencodePathIsReported()
    {
        ChainRun on = RunChain(carry: true, TwoSegments);
        ChainRun off = RunChain(carry: false, TwoSegments);
        float[] carried = Assert.Single(on.Heads);
        float[] encoded = Assert.Single(off.Heads);
        Assert.Equal(encoded.Length, carried.Length);
        int perFrame = carried.Length / MiniMaxH3Geometry.VideoLatentFrames(Context);
        List<string> perToken = [];
        for (int t = 0; t < carried.Length / perFrame; t++)
        {
            perToken.Add(RelativeL2(carried.AsSpan(t * perFrame, perFrame), encoded.AsSpan(t * perFrame, perFrame)).ToString("F3"));
        }
        output.WriteLine($"head rows rel L2 carried vs re-encoded: {RelativeL2(carried, encoded):F4}; per latent frame "
            + string.Join(" ", perToken));
        output.WriteLine($"seam step / median adjacent step: carry {SeamRatio(on.Frames):F3}, re-encode {SeamRatio(off.Frames):F3}; "
            + $"{on.Frames.Zip(off.Frames).Count(static pair => pair.First != pair.Second)} of {on.Frames.Length} bytes differ");

        Assert.All(carried, value => Assert.True(float.IsFinite(value)));
        // Segment 1 does not depend on the knob, so the delivered frames before the seam are the same in both arms.
        int segmentBytes = SegmentFrames * Size * Size * 3;
        Assert.Equal(off.Frames.AsSpan(0, segmentBytes).ToArray(), on.Frames.AsSpan(0, segmentBytes).ToArray());
    }

    /// <summary>Three segments: the third segment's carry straddles the second segment's preserved head (34 new frames against a
    /// 39-frame context), and its first two latent frames are exactly the second head's last two, because a fully masked row
    /// lands on its source at the final step.</summary>
    [Fact]
    public void AThreeSegmentCarryReadsThePreservedHeadBackExactly()
    {
        ChainRun on = RunChain(carry: true, ThreeSegments);

        AssertCarriedChain(on, ThreeSegments);
        Assert.Equal(2, on.Heads.Count);
        int latentFrames = MiniMaxH3Geometry.VideoLatentFrames(Context);
        int perFrame = on.Heads[0].Length / latentFrames;
        // Segment 2's latent frames 10..21 (of 22) are carried; 10 and 11 are its head's last two (of 12).
        int fromHead = 2 * latentFrames - MiniMaxH3Geometry.VideoLatentFrames(SegmentFrames);
        Assert.Equal(2, fromHead);
        Assert.Equal(on.Heads[0].AsSpan((latentFrames - fromHead) * perFrame, fromHead * perFrame).ToArray(),
            on.Heads[1].AsSpan(0, fromHead * perFrame).ToArray());
        Assert.NotEqual(on.Heads[0].AsSpan(0, perFrame).ToArray(), on.Heads[1].AsSpan(0, perFrame).ToArray());
    }

    /// <summary>The kept DiT's reserve for a segment that encodes no video leaves out exactly the video encoder's weights and its
    /// one-chunk activations; a segment with an end frame, a reference or a control still counts them, as does any chain without
    /// the carry.</summary>
    [Fact]
    public void TheResidencyReserveDropsTheVideoEncodeOnlyWhenNoVideoIsEncoded()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder);
        long encoderBytes = encoder.Encoder.EnumerateWeights().Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
        long activations = MiniMaxH3RecipePipeline.EstimateEncodeActivationBytes(encoder.Encoder.Config, Size, Size);

        long withEncode = recipe.EstimateConditioningReserveBytes(Size, Size);
        Assert.Equal(withEncode, recipe.EstimateConditioningReserveBytes(Size, Size, encodesVideo: true));
        Assert.Equal(withEncode - encoderBytes - activations,
            recipe.EstimateConditioningReserveBytes(Size, Size, encodesVideo: false));

        VideoRequest plain = new() { Prompt = "x" };
        VideoRequest ended = plain with { VideoEndFrame = new ImageData { Rgb = new byte[3], Width = 1, Height = 1 } };
        Assert.True(MiniMaxH3RecipePipeline.SegmentEncodesVideo(plain, latentCarry: false, isFinal: false));
        Assert.True(MiniMaxH3RecipePipeline.SegmentEncodesVideo(plain, latentCarry: false, isFinal: true));
        Assert.False(MiniMaxH3RecipePipeline.SegmentEncodesVideo(plain, latentCarry: true, isFinal: false));
        Assert.False(MiniMaxH3RecipePipeline.SegmentEncodesVideo(plain, latentCarry: true, isFinal: true));
        Assert.False(MiniMaxH3RecipePipeline.SegmentEncodesVideo(ended, latentCarry: true, isFinal: false));
        Assert.True(MiniMaxH3RecipePipeline.SegmentEncodesVideo(ended, latentCarry: true, isFinal: true));
        Assert.True(MiniMaxH3RecipePipeline.SegmentEncodesVideo(
            plain with { ReferenceImages = [new ImageData { Rgb = new byte[3], Width = 1, Height = 1 }] },
            latentCarry: true, isFinal: false));
    }

    /// <summary>Where main's tiled video decode leaves its spatial tiles when an allocation inside it faults: the same leak
    /// with the carry off (the first segment's decode is the same code either way), so it is outside this change.</summary>
    private const string MainDecoderTileLeak = "created at VaeTiling.ExtractTile < MiniMaxH3VideoVaeDecoder.TiledDecode";

    /// <summary>A fault at the carry's own allocations (the captured tail, the head's copy) and at points spread across the
    /// chain, and a cancel between the segments, each release every tensor the chain made, the held rows included (spread
    /// faults skip <see cref="MainDecoderTileLeak"/>).</summary>
    [Fact]
    public void EveryExitReleasesTheCarriedRows()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using CancellationTokenSource source = new();
        bool armed = false;
        long width = 0;
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, stageTiming: true,
            stageSink: line =>
            {
                if (armed && line.Contains("segment 2/2 carry", StringComparison.Ordinal))
                {
                    source.Cancel();
                }
            }, chainCarryLatents: true, videoSourceSink: rows => width = rows.Shape[1]);
        // A first chain fills the prompt cache, so every probed chain below makes only tensors it must release.
        Generate(recipe, TwoSegments, CancellationToken.None);
        int events;
        using (TensorFaultProbe counter = new())
        {
            Generate(recipe, TwoSegments, CancellationToken.None);
            Assert.Empty(counter.Leaks());
            events = counter.Events;
        }

        long carriedRows = (long)MiniMaxH3Geometry.VideoLatentFrames(Context) * (Size / 16 / 2) * (Size / 16 / 2);
        List<string> failures = [];
        bool CarryShaped(bool creation, Tensor tensor) =>
            creation && tensor.Shape.Rank == 2 && tensor.Shape[0] == carriedRows && tensor.Shape[1] == width;
        int carryFaults = 0;
        for (int occurrence = 1; occurrence <= 2; occurrence++)
        {
            int seen = 0;
            int wanted = occurrence;
            using TensorFaultProbe probe = new() { FailWhen = (creation, tensor) => CarryShaped(creation, tensor) && ++seen == wanted };
            Exception? error = Record.Exception(() => Generate(recipe, TwoSegments, CancellationToken.None));
            carryFaults += error is InjectedTensorFault ? 1 : 0;
            output.WriteLine($"carry allocation {occurrence}: {probe.FaultSite ?? "not reached"}");
            failures.AddRange(probe.Leaks().Select(leak => $"carry allocation {occurrence} ({probe.FaultSite}): {leak}"));
        }
        const int Points = 6;
        for (int i = 1; i <= Points; i++)
        {
            int n = (int)((long)events * i / (Points + 1));
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            Exception? error = Record.Exception(() => Generate(recipe, TwoSegments, CancellationToken.None));
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no fault raised" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Where(static leak => !leak.Contains(MainDecoderTileLeak, StringComparison.Ordinal))
                .Select(leak => $"event {n} ({probe.FaultSite}): {leak}"));
        }
        using (TensorFaultProbe probe = new())
        {
            armed = true;
            Assert.ThrowsAny<OperationCanceledException>(() => Generate(recipe, TwoSegments, source.Token));
            Assert.True(source.IsCancellationRequested);
            failures.AddRange(probe.Leaks().Select(leak => $"cancel between segments: {leak}"));
        }

        output.WriteLine($"{events} events per chain; carry allocations faulted {carryFaults} of 2; {Points} spread faults; one cancel.");
        Assert.Equal(2, carryFaults);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures.Take(40)));
    }

    internal static void AssertCarriedChain(ChainRun run, int frames)
    {
        Assert.Equal(frames, run.FrameCount);
        Assert.Equal(frames * Size * Size * 3, run.Frames.Length);
        Assert.Equal(0, run.EncoderPreloads);
        Assert.NotEmpty(run.Heads);
        int rows = MiniMaxH3Geometry.VideoLatentFrames(Context) * (Size / 16 / 2) * (Size / 16 / 2);
        Assert.All(run.Heads, head => Assert.Equal(0, head.Length % rows));
        Assert.All(run.Heads, head => Assert.All(head, value => Assert.True(float.IsFinite(value))));
    }

    /// <summary>One chain through the tiny recipe on <paramref name="device"/> (a new CPU backend when null; disposed), with its
    /// frames, tensor events, stage lines, video-encoder preloads and every head's source rows.</summary>
    internal static ChainRun RunChain(bool? carry, int total, IBackend? device = null)
    {
        IBackend inner = device ?? new CpuBackend();
        try
        {
            using MiniMaxH3TinyVideoEncoder encoder = new();
            EncoderPreloadCounter preloads = EncoderPreloadCounter.Create(inner, encoder.Encoder.EnumerateWeights(),
                out IBackend backend);
            List<string> lines = [];
            List<float[]> heads = [];
            using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder,
                stageTiming: true, stageSink: lines.Add, chainCarryLatents: carry,
                videoSourceSink: rows => heads.Add(ReadRows(rows)));
            using TensorFaultProbe counter = new();
            VideoGenerationResult result = Generate(recipe, total, CancellationToken.None);
            return new ChainRun([.. result.Frames.SelectMany(static frame => frame.Rgb)], result.Frames.Count, counter.Events,
                lines, preloads.Count, heads);
        }
        finally
        {
            inner.Dispose();
        }
    }

    private static VideoGenerationResult Generate(MiniMaxH3RecipePipeline recipe, int total, CancellationToken cancel)
    {
        VideoRequest request = new()
        {
            Prompt = "a lighthouse at dusk", Width = Size, Height = Size, Frames = SegmentFrames, Steps = 1, CfgScale = 1f,
            Seed = 3, ChainTotalFrames = total, ChainContextFrames = Context,
        };
        return recipe.Generate(request, new VideoEffectiveSettings
        {
            Width = Size, Height = Size, Frames = SegmentFrames, Fps = 24, Steps = 1, CfgScale = 1f, Seed = 3,
            ReferenceSizing = VideoReferenceSizing.Native, LockedFields = VideoLockedFields.None,
        }, progress: null, cancel);
    }

    private static unsafe float[] ReadRows(Tensor rows)
    {
        float[] values = new float[rows.ElementCount];
        new ReadOnlySpan<float>((void*)rows.DataPointer, values.Length).CopyTo(values);
        return values;
    }

    private static double RelativeL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double diff = 0, norm = 0;
        for (int i = 0; i < a.Length; i++)
        {
            diff += (a[i] - (double)b[i]) * (a[i] - (double)b[i]);
            norm += (double)b[i] * b[i];
        }
        return Math.Sqrt(diff / Math.Max(norm, 1e-30));
    }

    /// <summary>Mean absolute pixel step from the last frame before the seam to the first after it, over the clip's median
    /// adjacent-frame step.</summary>
    private static double SeamRatio(byte[] frames)
    {
        int frameBytes = Size * Size * 3, count = frames.Length / frameBytes;
        double Step(int f)
        {
            long sum = 0;
            for (int i = 0; i < frameBytes; i++)
            {
                sum += Math.Abs(frames[(f + 1) * frameBytes + i] - frames[f * frameBytes + i]);
            }
            return sum / (double)frameBytes;
        }
        List<double> steps = [.. Enumerable.Range(0, count - 1).Select(Step)];
        double seam = steps[SegmentFrames - 1];
        steps.Sort();
        return seam / Math.Max(steps[steps.Count / 2], 1e-9);
    }

    /// <summary>One chain's observations.</summary>
    internal sealed record ChainRun(byte[] Frames, int FrameCount, int Events, List<string> Lines, int EncoderPreloads,
        List<float[]> Heads);

    /// <summary>Counts <see cref="IBackend.PreloadWeights"/> calls that carry a video encoder weight, forwarding each.</summary>
    public class EncoderPreloadCounter : DispatchProxy
    {
        private IBackend _inner = null!;
        private HashSet<Tensor> _encoder = null!;

        public int Count { get; private set; }

        internal static EncoderPreloadCounter Create(IBackend inner, IEnumerable<Tensor> encoderWeights, out IBackend forwarding)
        {
            IBackend proxy = Create<IBackend, EncoderPreloadCounter>();
            EncoderPreloadCounter counter = (EncoderPreloadCounter)(object)proxy;
            counter._inner = inner;
            counter._encoder = new HashSet<Tensor>(encoderWeights, ReferenceEqualityComparer.Instance);
            forwarding = ForwardingBackend.Create(inner, intercept: proxy,
                intercepted: new HashSet<string>(StringComparer.Ordinal) { nameof(IBackend.PreloadWeights) });
            return counter;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name != nameof(IBackend.PreloadWeights))
            {
                throw new NotSupportedException(targetMethod?.Name);
            }
            List<Tensor> weights = [.. (IEnumerable<Tensor>)args![0]!];
            if (weights.Exists(_encoder.Contains))
            {
                Count++;
            }
            _inner.PreloadWeights(weights);
            return null;
        }
    }
}

/// <summary>The latent carry's counters on a CUDA device: no video encoder upload and no tail encode in the second segment, and
/// the chain's frames still delivered at the requested size.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3ChainCarryLatentsGpuTests
{
    [CudaDeviceFact]
    public void WithTheCarryOnACudaChainNeitherUploadsTheEncoderNorEncodesTheTail()
    {
        MiniMaxH3ChainCarryLatentsTests.ChainRun on = MiniMaxH3ChainCarryLatentsTests.RunChain(carry: true, 107,
            GpuDevices.OpenCuda());
        MiniMaxH3ChainCarryLatentsTests.ChainRun off = MiniMaxH3ChainCarryLatentsTests.RunChain(carry: false, 107,
            GpuDevices.OpenCuda());

        MiniMaxH3ChainCarryLatentsTests.AssertCarriedChain(on, 107);
        Assert.DoesNotContain("video encode", on.Lines[3]);
        Assert.Contains("video head from 12 carried latent frame(s), no encode", on.Lines[3]);
        Assert.Equal(1, off.EncoderPreloads);
        Assert.Contains("video encode chunk", off.Lines[3]);
    }
}
