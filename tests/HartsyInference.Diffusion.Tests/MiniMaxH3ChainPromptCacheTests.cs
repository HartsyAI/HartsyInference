using System.Diagnostics;
using System.Text.RegularExpressions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The video prompt cache across one chain. A chain with a start image presents that image to the text encoder on segment 0
/// only (the start image belongs to the opening shot), so every later segment's prompt is the plain text, and a final segment with an
/// end frame presents that frame: their encodes legitimately differ from segment 0's. Segment 0 now encodes those later prompts in
/// its own encoder residency, so segments 2..N hit the cache and make the encoder resident never again, with the chain's output
/// unchanged.</summary>
/// <remarks>Non-parallel: the tensor probe is a process-wide seam and one test changes a host-wide knob.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3ChainPromptCacheTests(ITestOutputHelper output)
{
    /// <summary>Three segments of 73 frames over a 39-frame carry: 73 + 34 + 34.</summary>
    private const int Size = 64, SegmentFrames = 73, ChainFrames = 141, Context = 39;

    private const string Prompt = "a lighthouse at dusk";

    /// <summary>Through the engine's video service, as the CLI sends it: a start-image chain encodes twice in segment 0 (its own
    /// image prompt and the later segments' plain one) and not at all after it. Pre-change, segment 2 missed and encoded again.
    /// The same request again is a full hit: no encode anywhere.</summary>
    [Fact]
    public async Task ThroughTheEngineAStartImageChainEncodesNothingAfterItsFirstSegment()
    {
        string family = "minimax-h3-chain-cache-" + Guid.NewGuid().ToString("N");
        MiniMaxH3TinyRecipe recipe = new(family, chainReady: true);
        VideoRecipeRegistry.Register(recipe);
        string checkpoint = Path.Combine(Path.GetTempPath(), family);
        Directory.CreateDirectory(checkpoint);
        try
        {
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = new() { Requested = family, Modality = Modality.Video, LocalPath = checkpoint };
            VideoRequest request = ChainRequest();

            byte[] first = Frames(await engine.Video.GenerateAsync(spec, request));
            List<string> firstLines = Prep(recipe.StageLines);
            Log(firstLines);
            Assert.Equal(3, firstLines.Count);
            Assert.Contains("prompt cache: positive miss, 1 later segment prompt(s) encoded ahead", firstLines[0]);
            AssertNoEncode(firstLines[1]);
            AssertNoEncode(firstLines[2]);
            Assert.Equal(2, recipe.Last!.TextEncodes);

            recipe.StageLines.Clear();
            byte[] again = Frames(await engine.Video.GenerateAsync(spec, request));
            List<string> againLines = Prep(recipe.StageLines);
            Assert.All(againLines, AssertNoEncode);
            Assert.Equal(2, recipe.Last.TextEncodes);
            Assert.Equal(first, again);
        }
        finally
        {
            Directory.Delete(checkpoint, recursive: true);
        }
    }

    /// <summary>The per-segment encode (the seam off) against the encode ahead, on a start-and-end-image chain and on a text-only
    /// one: the frames are bit-identical, a hit returning the bytes segment 0 stored. With the seam off the old behaviour is back:
    /// segment 2 encodes the plain prompt and segment 3 its end-frame prompt; ahead, segment 0 encodes all three and the encoder is
    /// made resident once per chain instead of three times. The text-only chain has one presentation, encoded once either way.</summary>
    [Fact]
    public void EncodingAheadChangesNoFrameAndMakesTheEncoderResidentOnce()
    {
        VideoRequest withImages = ChainRequest() with { VideoEndFrame = Image(11) };
        Run perSegment = RunChain(withImages, lookahead: false);
        Run ahead = RunChain(withImages, lookahead: true);
        Log(perSegment.Lines);
        Log(ahead.Lines);

        Assert.Equal(perSegment.Frames, ahead.Frames);
        Assert.Equal(3, perSegment.Encodes);
        Assert.Equal(3, ahead.Encodes);
        Assert.Equal(3, perSegment.EncoderResidencies);
        Assert.Equal(1, ahead.EncoderResidencies);
        Assert.Contains("prompt cache: positive miss", perSegment.Lines[1]);
        Assert.Contains("prompt cache: positive miss", perSegment.Lines[2]);
        Assert.Contains("prompt cache: positive miss, 2 later segment prompt(s) encoded ahead", ahead.Lines[0]);
        AssertNoEncode(ahead.Lines[1]);
        AssertNoEncode(ahead.Lines[2]);

        VideoRequest textOnly = ChainRequest() with { InitImage = null };
        Run plainPerSegment = RunChain(textOnly, lookahead: false);
        Run plainAhead = RunChain(textOnly, lookahead: true);
        Assert.Equal(plainPerSegment.Frames, plainAhead.Frames);
        Assert.Equal(1, plainPerSegment.Encodes);
        Assert.Equal(1, plainAhead.Encodes);
        Assert.DoesNotContain("encoded ahead", plainAhead.Lines[0]);
    }

    /// <summary>The encode ahead keeps the key's protection: a host-wide knob change between segments 1 and 2 makes segment 2 miss
    /// and encode again (its key carries the new generation), and a changed prompt misses from segment 0 on.</summary>
    [Fact]
    public void AKnobChangeBetweenSegmentsOrAChangedPromptStillMisses()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        List<string> lines = [];
        bool bumped = false;
        bool hadOverride = KnobStore.HasOverride(EngineKnobs.StageProfile);
        bool previous = EngineKnobs.StageProfile.Value;
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, stageTiming: true,
            line =>
            {
                lines.Add(line);
                if (bumped && line.StartsWith("[MiniMaxH3] stages segment 1/3 finish", StringComparison.Ordinal))
                {
                    // A settings save between the segments; the stage timing is forced on, so the value changes nothing.
                    KnobStore.Set(EngineKnobs.StageProfile, !previous);
                }
            }, withVision: true);
        try
        {
            recipe.Generate(ChainRequest(), Settings(), progress: null, CancellationToken.None);
            Assert.Equal(2, recipe.TextEncodes);

            lines.Clear();
            recipe.Generate(ChainRequest() with { Prompt = "a lighthouse at dawn" }, Settings(), progress: null,
                CancellationToken.None);
            Assert.Equal(4, recipe.TextEncodes);
            Assert.Contains("positive miss, 1 later segment prompt(s) encoded ahead", Prep(lines)[0]);

            lines.Clear();
            bumped = true;
            recipe.Generate(ChainRequest(), Settings(), progress: null, CancellationToken.None);
            List<string> prep = Prep(lines);
            Log(prep);
            // Segment 0 hits (the generation had not moved yet); segment 2 misses under the new one; segment 3 hits segment 2's.
            AssertNoEncode(prep[0]);
            Assert.Contains("prompt cache: positive miss", prep[1]);
            AssertNoEncode(prep[2]);
            Assert.Equal(5, recipe.TextEncodes);
        }
        finally
        {
            if (hadOverride)
            {
                KnobStore.Set(EngineKnobs.StageProfile, previous);
            }
            else
            {
                KnobStore.Clear(EngineKnobs.StageProfile);
            }
        }
    }

    /// <summary>A cancel while segment 0 is assembled stops the chain before segment 1 and releases every tensor the request made,
    /// the vision inputs built for the later segments included; the entries segment 0 completed stay valid, so the next chain
    /// encodes nothing.</summary>
    [Fact]
    public void ACancelBetweenSegmentsReleasesEveryTensor()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using CancellationTokenSource source = new();
        bool armed = false;
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, stageTiming: true,
            line =>
            {
                if (armed && line.StartsWith("[MiniMaxH3] stages segment 1/3 finish", StringComparison.Ordinal))
                {
                    source.Cancel();
                }
            }, withVision: true);
        VideoRequest request = ChainRequest() with { VideoEndFrame = Image(11) };
        // Warm the pipeline's lazily built state on another prompt, so the probe sees only this request's tensors.
        recipe.Generate(request with { Prompt = "warm up" }, Settings(), progress: null, CancellationToken.None);
        int warm = recipe.TextEncodes;
        armed = true;

        using (TensorFaultProbe probe = new())
        {
            Assert.Throws<OperationCanceledException>(() =>
                recipe.Generate(request, Settings(), progress: null, source.Token));
            List<string> leaks = Leaks(probe);
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        }
        Assert.Equal(warm + 3, recipe.TextEncodes);

        recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        Assert.Equal(warm + 3, recipe.TextEncodes);
    }

    /// <summary>A fault in an encode run ahead (the tensor fault hook) surfaces, releases every tensor, and caches nothing from
    /// that encoder residency, segment 0's own prompt included: the next chain encodes all of them again.</summary>
    [Fact]
    public void AFaultInAnEncodeAheadLeaksNothingAndCachesNothing()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, withVision: true);
        VideoRequest request = ChainRequest();
        recipe.Generate(request with { Prompt = "warm up" }, Settings(), progress: null, CancellationToken.None);
        int start = recipe.TextEncodes;

        using (TensorFaultProbe probe = new()
        {
            // The first tensor the encoder makes once the encode ahead has started (the second encode of this request).
            FailWhen = (creation, _) => creation && recipe.TextEncodes == start + 2
                && new StackTrace(false).ToString().Contains("MiniMaxH3TextEncoder", StringComparison.Ordinal),
        })
        {
            Assert.Throws<InjectedTensorFault>(() =>
                recipe.Generate(request, Settings(), progress: null, CancellationToken.None));
            Assert.NotNull(probe.FaultSite);
            List<string> leaks = Leaks(probe);
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        }

        recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        Assert.Equal(start + 4, recipe.TextEncodes);
    }

    internal static VideoRequest ChainRequest() => new()
    {
        Prompt = Prompt, Width = Size, Height = Size, Frames = SegmentFrames, Steps = 1, CfgScale = 1f, Seed = 3,
        ChainTotalFrames = ChainFrames, ChainContextFrames = Context, InitImage = Image(7),
    };

    internal static VideoEffectiveSettings Settings() => new()
    {
        Width = Size,
        Height = Size,
        Frames = SegmentFrames,
        Fps = 24,
        Steps = 1,
        CfgScale = 1f,
        Seed = 3,
        ReferenceSizing = VideoReferenceSizing.Native,
        LockedFields = VideoLockedFields.None,
    };

    internal static ImageData Image(int seed)
    {
        Random random = new(seed);
        byte[] rgb = new byte[Size * Size * 3];
        random.NextBytes(rgb);
        return new ImageData { Rgb = rgb, Width = Size, Height = Size };
    }

    /// <summary>One chain on a fresh tiny pipeline over <paramref name="inner"/> (the CPU when null), counting the text encoder's
    /// residencies: the preloads that carried its language blocks.</summary>
    internal static Run RunChain(VideoRequest request, bool lookahead, IBackend? inner = null)
    {
        inner ??= new CpuBackend();
        MiniMaxH3EncodeStageTests.PreloadRecorder recorder =
            MiniMaxH3EncodeStageTests.PreloadRecorder.Create(inner, out IBackend backend);
        try
        {
            using MiniMaxH3TinyVideoEncoder encoder = new();
            List<string> lines = [];
            using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder,
                stageTiming: true, lines.Add, withVision: true, chainPromptLookahead: lookahead);
            recorder.TextBlocks = new HashSet<object>(recipe.TextEncoderPreloadSet(vision: false),
                ReferenceEqualityComparer.Instance);
            VideoGenerationResult result = recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
            return new Run(Frames(result), Prep(lines), recipe.TextEncodes, recorder.TextPreloads);
        }
        finally
        {
            inner.Dispose();
        }
    }

    internal sealed record Run(byte[] Frames, List<string> Lines, int Encodes, int EncoderResidencies);

    /// <summary>The probe's leaks less one that predates this change and occurs on every vision encode, chained or not:
    /// <c>Qwen3VlVisionEncoder.Reshape2dTo3d</c> copies the patches into a new tensor that <c>Forward</c> never disposes.</summary>
    private static List<string> Leaks(TensorFaultProbe probe) =>
        [.. probe.Leaks().Where(static leak => !leak.Contains("Qwen3VlVisionEncoder.Reshape2dTo3d", StringComparison.Ordinal))];

    private static byte[] Frames(VideoGenerationResult result) => [.. result.Frames.SelectMany(static frame => frame.Rgb)];

    private static List<string> Prep(List<string> lines) =>
        [.. lines.Where(static line => line.Contains(" prep: ", StringComparison.Ordinal))];

    /// <summary>A segment that hit the cache: no encoder upload, no encode, a positive hit.</summary>
    internal static void AssertNoEncode(string prepLine)
    {
        Assert.Contains("prompt cache: positive hit", prepLine);
        Assert.DoesNotContain("text encoder upload", prepLine);
        Assert.False(Regex.IsMatch(prepLine, @"\| text encode \d"), prepLine);
    }

    private void Log(IEnumerable<string> lines)
    {
        foreach (string line in lines)
        {
            output.WriteLine(line);
        }
    }
}

/// <summary>The same chain on a CUDA device: the text encoder is uploaded once per chain with the encode ahead (three times
/// without it), later segments run no encode, and the frames are bit-identical to the per-segment encode's.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3ChainPromptCacheGpuTests
{
    [CudaDeviceFact]
    public void AStartAndEndImageChainUploadsTheTextEncoderOnceAndChangesNoFrame()
    {
        VideoRequest request = MiniMaxH3ChainPromptCacheTests.ChainRequest() with
        {
            VideoEndFrame = MiniMaxH3ChainPromptCacheTests.Image(11),
        };
        MiniMaxH3ChainPromptCacheTests.Run perSegment =
            MiniMaxH3ChainPromptCacheTests.RunChain(request, lookahead: false, GpuDevices.OpenCuda());
        MiniMaxH3ChainPromptCacheTests.Run ahead =
            MiniMaxH3ChainPromptCacheTests.RunChain(request, lookahead: true, GpuDevices.OpenCuda());

        Assert.Equal(perSegment.Frames, ahead.Frames);
        Assert.Equal(3, perSegment.EncoderResidencies);
        Assert.Equal(1, ahead.EncoderResidencies);
        Assert.Equal(3, ahead.Encodes);
        MiniMaxH3ChainPromptCacheTests.AssertNoEncode(ahead.Lines[1]);
        MiniMaxH3ChainPromptCacheTests.AssertNoEncode(ahead.Lines[2]);
    }
}
