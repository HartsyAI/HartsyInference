using System.Reflection;
using System.Text.RegularExpressions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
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
        Assert.Equal(perSegment.Audio, ahead.Audio);
        // The conditioning itself, not only what the tiny DiT makes of it: every encoding a segment read (segment 0's image
        // prompt, the plain prompt, the end-frame prompt) has the same key and the same bytes whichever segment encoded it.
        Assert.Equal(3, ahead.Cache.Count);
        Assert.Equal(perSegment.Cache.Keys.Order(), ahead.Cache.Keys.Order());
        foreach ((string key, byte[] bytes) in perSegment.Cache)
        {
            Assert.Equal(bytes, ahead.Cache[key]);
        }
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

    /// <summary>With guidance on, segment 0 also encodes the negative (plain text, no vision). The encode ahead skips it, since every
    /// later segment's negative is that same key, and segments 2..N hit both. Frames, soundtrack and every stored encoding equal the
    /// per-segment encode's.</summary>
    [Fact]
    public void WithGuidanceLaterSegmentsHitThePositiveAndTheNegative()
    {
        VideoRequest request = ChainRequest() with { VideoEndFrame = Image(11), NegativePrompt = "blurry" };
        Run perSegment = RunChain(request, lookahead: false, cfgScale: 2f);
        Run ahead = RunChain(request, lookahead: true, cfgScale: 2f);
        Log(ahead.Lines);

        Assert.Equal(perSegment.Frames, ahead.Frames);
        Assert.Equal(perSegment.Audio, ahead.Audio);
        Assert.Equal(perSegment.Cache.Keys.Order(), ahead.Cache.Keys.Order());
        foreach ((string key, byte[] bytes) in perSegment.Cache)
        {
            Assert.Equal(bytes, ahead.Cache[key]);
        }
        // Image prompt, negative, plain prompt, end-frame prompt: four encodes either way, one residency ahead.
        Assert.Equal(4, ahead.Cache.Count);
        Assert.Equal(4, perSegment.Encodes);
        Assert.Equal(4, ahead.Encodes);
        Assert.Equal(1, ahead.EncoderResidencies);
        Assert.Contains("prompt cache: positive miss, negative miss, 2 later segment prompt(s) encoded ahead", ahead.Lines[0]);
        for (int segment = 1; segment < 3; segment++)
        {
            Assert.Contains("prompt cache: positive hit, negative hit", ahead.Lines[segment]);
            AssertNoEncode(ahead.Lines[segment]);
        }
        Assert.Contains("prompt cache: positive miss, negative hit", perSegment.Lines[1]);
    }

    /// <summary>A fault at every tensor event this PR adds to a start-and-end-image chain's segment 0, each in its own run: building the
    /// end frame's vision input for the final segment, and the encode-ahead window (the plain prompt's encode and the end frame's,
    /// whose vision tower runs, up to the end frame's returned hidden states). The window's release and cache puts make no tensor
    /// events; a fault anywhere before them must leave the window's puts undone. Each run raises the injected fault on the event the
    /// counting run recorded there, leaves no tensor, and caches nothing from the window, so the next chain encodes all three again.
    /// </summary>
    /// <remarks>Excluded, by event identity: within each encode ahead, the language model's events, from the first rope table (the
    /// first <c>[1, tokens, headDim]</c> tensor of that encode) to the materialization of its returned <c>[tokens, width]</c> hidden
    /// states. Faults there leak on main too, in the H3 text encoder's own path for every encode, not only the ones run ahead:
    /// <c>MRopeTable.BuildTensors</c> (Core) fills its tables with no disposal on a fault, <c>LanguageBlock.Forward</c> leaves each
    /// layer's temporaries, and <c>Encode</c>'s <c>states</c> copy is not disposed on a fault. They are the follow-up "text-encoder
    /// fault-path leaks, separate PR". The test asserts every excluded event is a per-token text tensor of that encode.</remarks>
    [Fact]
    public void AFaultAtEveryEventThisPrAddsLeaksNothingAndCachesNothing()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, withVision: true);
        VideoRequest request = ChainRequest() with { VideoEndFrame = Image(11) };
        recipe.Generate(request with { Prompt = "warm up" }, Settings(), progress: null, CancellationToken.None);

        // Measured on a prompt of the same token count, so the sweep's own prompt is never cached.
        const string measured = "a lighthouse at dawn";
        (int plainTokens, int endFrameTokens) = PromptTokens(Prompt);
        Assert.Equal((plainTokens, endFrameTokens), PromptTokens(measured));
        List<RecordedEvent> events = RecordEvents(recipe, request with { Prompt = measured });
        (List<int> owned, List<int> excluded) = ClassifyEvents(events, plainTokens, endFrameTokens);
        output.WriteLine($"{events.Count} events in the request; {owned.Count} owned by this PR, each faulted; {excluded.Count} "
            + "excluded (the two encodes' language-model events).");
        foreach (int index in excluded)
        {
            RecordedEvent e = events[index];
            int tokens = e.Encode == 2 ? plainTokens : endFrameTokens;
            Assert.True(e.IsPerTokenText(tokens), $"event {index + 1} ({e}) is excluded but is not a per-token text tensor.");
        }
        Assert.True(owned.Count > 500, $"only {owned.Count} owned events.");

        List<string> failures = [];
        foreach (int index in owned)
        {
            int atStart = recipe.TextEncodes;
            using TensorFaultProbe probe = new() { FailAtEvent = index + 1 };
            Exception? error = Record.Exception(() =>
                recipe.Generate(request, Settings(), progress: null, CancellationToken.None));
            string at = $"event {index + 1} ({events[index]})";
            if (probe.FaultSite is null || probe.FaultTensor is null)
            {
                failures.Add($"{at}: no fault was raised.");
                continue;
            }
            if (!probe.FaultTensor.Shape.Equals(events[index].Shape))
            {
                failures.Add($"{at}: the fault landed on {probe.FaultTensor.Shape}, not the recorded event.");
            }
            if (error is not InjectedTensorFault)
            {
                failures.Add($"{at}: {(error is null ? "no exception" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"{at}: {leak}"));
            if (recipe.TextEncodes > atStart + 3)
            {
                failures.Add($"{at}: {recipe.TextEncodes - atStart} encodes; segment 0 has three.");
            }
        }
        Assert.True(failures.Count == 0, $"{failures.Count} problems:{Environment.NewLine}"
            + string.Join(Environment.NewLine, failures.Take(40)));

        int before = recipe.TextEncodes;
        recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        Assert.Equal(before + 3, recipe.TextEncodes);
    }

    /// <summary>One tensor event of a request: a creation or a host-buffer allocation, the tensor's shape, and which of the request's
    /// encodes was running (0 before the first, 1 for segment 0's own, 2 and 3 for the encodes ahead).</summary>
    private sealed record RecordedEvent(bool Creation, TensorShape Shape, int Encode, Tensor Tensor)
    {
        /// <summary>A tensor with one row per token of the encode's presentation: the embeddings, rope tables, a layer's temporaries
        /// (head-major ones carry the tokens one axis later) or the returned states.</summary>
        public bool IsPerTokenText(int tokens) => Shape.Rank switch
        {
            2 => Shape[0] == tokens,
            3 => Shape[0] == 1 && Shape[1] == tokens,
            4 => Shape[0] == 1 && Shape[2] == tokens,
            _ => false,
        };

        public override string ToString() => $"{(Creation ? "create" : "allocate")} {Shape} in encode {Encode}";
    }

    /// <summary>Every tensor event of one uncancelled chain, in order.</summary>
    private static List<RecordedEvent> RecordEvents(MiniMaxH3RecipePipeline recipe, VideoRequest request)
    {
        int start = recipe.TextEncodes;
        List<RecordedEvent> events = [];
        using (TensorFaultProbe counter = new()
        {
            FailWhen = (creation, tensor) =>
            {
                events.Add(new RecordedEvent(creation, tensor.Shape, recipe.TextEncodes - start, tensor));
                return false;
            },
        })
        {
            recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        }
        return events;
    }

    /// <summary>Splits the events into those this PR adds to segment 0 and the excluded language-model ranges, by identity:
    /// <list type="bullet">
    /// <item>the end frame's vision input: the second <c>[3, H, W]</c> image created before any encode (the first is segment 0's
    /// start image), and its allocation;</item>
    /// <item>the window: every event while encode 2 or 3 runs, up to the allocation of encode 3's returned states;</item>
    /// <item>excluded from the window: in each of encodes 2 and 3, the first <c>[1, tokens, headDim]</c> creation (the rope table)
    /// through the allocation of that encode's <c>[tokens, width]</c> result.</item>
    /// </list></summary>
    private static (List<int> Owned, List<int> Excluded) ClassifyEvents(List<RecordedEvent> events, int plainTokens,
        int endFrameTokens)
    {
        List<int> owned = [], excluded = [];
        int images = 0;
        Tensor? laterImage = null;
        Tensor? result = null;
        bool inLanguage = false, done = false;
        int languageEncode = 0;
        for (int i = 0; i < events.Count && !done; i++)
        {
            RecordedEvent e = events[i];
            if (e.Encode == 0)
            {
                if (e.Creation && e.Shape.Rank == 3 && e.Shape[0] == 3 && e.Shape[1] == Size && e.Shape[2] == Size && ++images == 2)
                {
                    laterImage = e.Tensor;
                }
                if (laterImage is not null && ReferenceEquals(e.Tensor, laterImage))
                {
                    owned.Add(i);
                }
                continue;
            }
            if (e.Encode < 2)
            {
                continue;
            }
            int tokens = e.Encode == 2 ? plainTokens : endFrameTokens;
            if (!inLanguage && e.Creation && languageEncode != e.Encode && e.Shape.Rank == 3 && e.Shape[0] == 1
                && e.Shape[1] == tokens && e.Shape[2] == MiniMaxH3TinyRecipe.TextHeadDim)
            {
                inLanguage = true;
                languageEncode = e.Encode;
            }
            if (!inLanguage)
            {
                owned.Add(i);
                continue;
            }
            excluded.Add(i);
            if (e.Creation && e.Shape.Rank == 2 && e.Shape[0] == tokens && e.Shape[1] == Duo.MiniMaxH3DuoForwardTests.TextDim)
            {
                result = e.Tensor;
            }
            else if (!e.Creation && result is not null && ReferenceEquals(e.Tensor, result))
            {
                inLanguage = false;
                result = null;
                done = e.Encode == 3;
            }
        }
        Assert.NotNull(laterImage);
        Assert.True(done, "the end-frame encode's result was never allocated.");
        return (owned, excluded);
    }

    /// <summary>Tokens of the two presentations segment 0 encodes ahead: the plain prompt, and the prompt behind one end-frame block.</summary>
    private static (int Plain, int EndFrame) PromptTokens(string prompt)
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        using HartsyInference.ModelAssets.Tokenizers.Qwen2Tokenizer tokenizer = new();
        return (HartsyInference.Diffusion.Models.TextEncoders.MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, prompt)
                .TokenIds.Length,
            HartsyInference.Diffusion.Models.TextEncoders.MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, prompt,
                [HartsyInference.Diffusion.Models.TextEncoders.MiniMaxH3TextEncoding.Image(tower.Encoder.VisionTokenCount(Size, Size))])
                .TokenIds.Length);
    }

    /// <summary>A cancel inside the encode-ahead window: once between segment 0's own encode and the first encode ahead, and once
    /// during the end-frame encode ahead, which runs the vision tower. Each surfaces as <see cref="OperationCanceledException"/>,
    /// leaves no tensor and caches nothing from the window.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void ACancelInsideTheEncodeAheadLeaksNothingAndCachesNothing(int atEncode)
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, withVision: true);
        VideoRequest request = ChainRequest() with { VideoEndFrame = Image(11) };
        recipe.Generate(request with { Prompt = "warm up" }, Settings(), progress: null, CancellationToken.None);
        int start = recipe.TextEncodes;

        using CancellationTokenSource source = new();
        int seen = 0;
        using (TensorFaultProbe probe = new()
        {
            // Encode 2 cancels at its first tensor, before the encoder's first check; encode 3 cancels a few tensors into the
            // vision tower's run.
            FailWhen = (_, _) =>
            {
                if (recipe.TextEncodes == start + atEncode && ++seen == (atEncode == 2 ? 1 : 20))
                {
                    source.Cancel();
                }
                return false;
            },
        })
        {
            Assert.Throws<OperationCanceledException>(() =>
                recipe.Generate(request, Settings(), progress: null, source.Token));
            Assert.True(source.IsCancellationRequested);
            List<string> leaks = probe.Leaks();
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        }
        Assert.Equal(start + atEncode, recipe.TextEncodes);

        recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        Assert.Equal(start + atEncode + 3, recipe.TextEncodes);
    }

    /// <summary>A fault while segment 0 builds a later segment's vision input (the end frame's tensor, before any encode) releases
    /// everything and caches nothing.</summary>
    [Fact]
    public void AFaultBuildingALaterSegmentsVisionInputLeaksNothing()
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, withVision: true);
        VideoRequest request = ChainRequest() with { VideoEndFrame = Image(11) };
        recipe.Generate(request with { Prompt = "warm up" }, Settings(), progress: null, CancellationToken.None);
        int start = recipe.TextEncodes;

        // Segment 0 makes two [3, 64, 64] images before its first encode: its start image's vision input, then the end frame's
        // for the final segment. Fault the second.
        int images = 0;
        using (TensorFaultProbe probe = new()
        {
            FailWhen = (creation, tensor) => creation && recipe.TextEncodes == start && tensor.Shape.Rank == 3
                && tensor.Shape[0] == 3 && tensor.Shape[1] == Size && tensor.Shape[2] == Size && ++images == 2,
        })
        {
            Assert.Throws<InjectedTensorFault>(() =>
                recipe.Generate(request, Settings(), progress: null, CancellationToken.None));
            Assert.NotNull(probe.FaultSite);
            List<string> leaks = probe.Leaks();
            Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        }
        Assert.Equal(start, recipe.TextEncodes);

        recipe.Generate(request, Settings(), progress: null, CancellationToken.None);
        Assert.Equal(start + 3, recipe.TextEncodes);
    }

    /// <summary>A chain with a reference image, video or audio keeps the per-segment encode: no later segment's request is built for
    /// the encode ahead.</summary>
    [Fact]
    public void AChainWithReferenceInputsIsNotEncodedAhead()
    {
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan = MiniMaxH3ChainPlanner.Plan(ChainFrames, Context, SegmentFrames);
        Assert.Equal(3, plan.Count);
        VideoRequest plain = ChainRequest();
        Assert.Equal(2, MiniMaxH3RecipePipeline.LaterSegmentRequests(plain, plan, 3)!.Count);

        AudioClip clip = new() { Data = [1, 2, 3], Format = "wav" };
        Assert.Null(MiniMaxH3RecipePipeline.LaterSegmentRequests(plain with { ReferenceImages = [Image(13)] }, plan, 3));
        Assert.Null(MiniMaxH3RecipePipeline.LaterSegmentRequests(
            plain with { ReferenceVideos = [new ReferenceVideo { Video = new VideoClip { Data = [1, 2, 3] } }] }, plan, 3));
        Assert.Null(MiniMaxH3RecipePipeline.LaterSegmentRequests(plain with { ReferenceAudios = [clip] }, plan, 3));
    }

    /// <summary>A reference-image chain through the recipe: no encode ahead, and each segment encodes exactly as with the seam off.</summary>
    [Fact]
    public void AReferenceImageChainEncodesPerSegmentAsBefore()
    {
        VideoRequest request = ChainRequest() with { InitImage = null, ReferenceImages = [Image(13)] };
        Run perSegment = RunChain(request, lookahead: false);
        Run ahead = RunChain(request, lookahead: true);
        Log(ahead.Lines);

        Assert.All(ahead.Lines, static line => Assert.DoesNotContain("encoded ahead", line));
        Assert.Equal(perSegment.Encodes, ahead.Encodes);
        Assert.Equal(perSegment.EncoderResidencies, ahead.EncoderResidencies);
        Assert.Equal(perSegment.Frames, ahead.Frames);
        for (int segment = 0; segment < 3; segment++)
        {
            Assert.Equal(PromptCacheNote(perSegment.Lines[segment]), PromptCacheNote(ahead.Lines[segment]));
        }
    }

    private static string PromptCacheNote(string prepLine) =>
        Regex.Match(prepLine, @"prompt cache: [^|]*").Value.Trim();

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
            List<string> leaks = probe.Leaks();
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
            // The first tensor made once the encode ahead has started (the counter moves just before each encode runs, and
            // this is the request's second), which is the encoder's own. No call-stack match: inlining differs by platform.
            FailWhen = (creation, _) => creation && recipe.TextEncodes == start + 2,
        })
        {
            Assert.Throws<InjectedTensorFault>(() =>
                recipe.Generate(request, Settings(), progress: null, CancellationToken.None));
            Assert.NotNull(probe.FaultSite);
            List<string> leaks = probe.Leaks();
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

    internal static VideoEffectiveSettings Settings(float cfgScale = 1f) => new()
    {
        Width = Size,
        Height = Size,
        Frames = SegmentFrames,
        Fps = 24,
        Steps = 1,
        CfgScale = cfgScale,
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
    internal static Run RunChain(VideoRequest request, bool lookahead, IBackend? inner = null, float cfgScale = 1f)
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
            VideoGenerationResult result = recipe.Generate(request with { CfgScale = cfgScale }, Settings(cfgScale),
                progress: null, CancellationToken.None);
            return new Run(Frames(result), Prep(lines), recipe.TextEncodes, recorder.TextPreloads, AudioSamples(result),
                CacheEntries(recipe));
        }
        finally
        {
            inner.Dispose();
        }
    }

    /// <param name="Audio">The soundtrack's samples, channel after channel; empty when the result has none.</param>
    /// <param name="Cache">Every prompt-cache entry the chain left, by key: the hidden-state bytes and tag runs each segment read.</param>
    internal sealed record Run(byte[] Frames, List<string> Lines, int Encodes, int EncoderResidencies, float[] Audio,
        IReadOnlyDictionary<string, byte[]> Cache);

    private static float[] AudioSamples(VideoGenerationResult result) =>
        result.Audio is null ? [] : [.. result.Audio.Channels.SelectMany(static channel => channel)];

    /// <summary>The pipeline's prompt cache, read through reflection (it is private and only test code looks inside): each key's
    /// stored hidden-state bytes followed by its tag runs.</summary>
    private static Dictionary<string, byte[]> CacheEntries(MiniMaxH3RecipePipeline recipe)
    {
        const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
        object cache = typeof(MiniMaxH3RecipePipeline).GetField("_promptCache", Private)!.GetValue(recipe)!;
        System.Collections.IEnumerable recency =
            (System.Collections.IEnumerable)cache.GetType().GetField("_recency", Private)!.GetValue(cache)!;
        Dictionary<string, byte[]> entries = new(StringComparer.Ordinal);
        foreach (object entry in recency)
        {
            Type type = entry.GetType();
            string key = type.GetProperty("Key")!.GetValue(entry)!.ToString()!;
            byte[] bytes = (byte[])type.GetProperty("Bytes")!.GetValue(entry)!;
            string runs = string.Join(";", ((System.Collections.IEnumerable)type.GetProperty("TagRuns")!.GetValue(entry)!)
                .Cast<object>());
            entries[key] = [.. bytes, .. System.Text.Encoding.UTF8.GetBytes(runs)];
        }
        return entries;
    }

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
