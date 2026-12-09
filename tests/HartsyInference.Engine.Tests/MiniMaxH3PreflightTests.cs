using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>MiniMax-H3's two-stage VRAM pre-flight. The rule under test: a request the previous check (target plus 512
/// rows) accepts is never refused, whatever the exact sequence turns out to be; stage (a)'s bound brackets the exact
/// sequence the pipeline packs.</summary>
/// <remarks>The text side runs the real embedded Qwen tokenizer through <see cref="MiniMaxH3TextEncoding.Build(Qwen2Tokenizer, string, IReadOnlyList{MiniMaxH3TextEncoding.Condition}?, bool)"/>,
/// vision blocks the encoder's own <see cref="MiniMaxH3TextEncoder.VisionTokenCount(Qwen3VlVisionConfig, int, int)"/>,
/// reference clips the pipeline's <see cref="MiniMaxH3RecipePipeline.ReferenceClipShape"/>, and the exact length the
/// pipeline's layout factory. A clip's latent length is <see cref="MiniMaxH3Geometry.VideoLatentFrames"/> of its kept
/// frames, which is what the VAE encoder yields on the grid (17-frame clips of 5 tokens, minus 3 dropped); running the
/// encoder itself needs its weights.</remarks>
public sealed class MiniMaxH3PreflightTests
{
    private static readonly Qwen2Tokenizer Tokenizer = new();
    private static readonly Qwen3VlVisionConfig VisionConfig = Qwen3VlVisionConfig.Qwen3Vl8B;

    /// <summary>Decoded facts the pipeline learns only by decoding: a video's frame count and size, and an audio
    /// clip's latent length.</summary>
    private sealed class Media
    {
        public Dictionary<VideoClip, (int Frames, int Width, int Height)> Videos { get; } = [];
        public Dictionary<AudioClip, int> Audio { get; } = [];
    }

    private sealed record Shape(string Name, int Width, int Height, int Frames, VideoRequest Request, Media Media,
        bool Guided = false);

    public static TheoryData<string> ShapeNames()
    {
        TheoryData<string> data = new();
        foreach (Shape shape in Shapes())
        {
            data.Add(shape.Name);
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(ShapeNames))]
    public void EarlyBoundBracketsTheExactSequence(string name)
    {
        Shape shape = Shapes().Single(s => s.Name == name);
        MiniMaxH3SequenceBound.EarlyBound early = Early(shape);
        int exact = Exact(shape);

        Assert.True(early.LowerRows <= exact, $"{name}: lower {early.LowerRows} > exact {exact}");
        Assert.True(early.UpperRows >= exact, $"{name}: upper {early.UpperRows} < exact {exact}");
    }

    [Theory]
    [MemberData(nameof(ShapeNames))]
    public void ARequestTheOldCheckAcceptsIsNeverRefused(string name)
    {
        Shape shape = Shapes().Single(s => s.Name == name);
        MiniMaxH3SequenceBound.EarlyBound early = Early(shape);
        int exact = Exact(shape);
        int target = early.TargetRows;
        int legacy = target + MiniMaxH3SequenceBound.LegacyNonTargetAllowance;
        int hi = Math.Max(exact, legacy) + 64;
        int accepted = 0, refusedByBoth = 0;

        foreach (Func<int, bool> stageA in Predicates(target, hi))
        {
            // Stage (b) reads free VRAM again after encoding: it may see the same card, or one with less free.
            foreach (Func<int, bool> stageB in new[] { stageA, static _ => false })
            {
                bool oldAccepts = stageA(legacy);
                MiniMaxH3SequenceBound.EarlyDecision early2 = MiniMaxH3SequenceBound.DecideEarly(target, early, stageA);
                bool newRefuses = early2.Refuse
                    || MiniMaxH3SequenceBound.DecideExact(stageB(exact), early2.LegacyRefuses)
                        == MiniMaxH3SequenceBound.ExactAction.Refuse;
                Assert.False(oldAccepts && newRefuses, $"{name}: the old check accepts but the new one refuses");
                Assert.Equal(!oldAccepts, early2.LegacyRefuses);
                accepted += oldAccepts ? 1 : 0;
                refusedByBoth += !oldAccepts && newRefuses ? 1 : 0;
            }
        }
        // The sweep covers both verdicts, so the assertion above is not vacuous.
        Assert.True(accepted > 0);
        Assert.True(refusedByBoth > 0);
    }

    [Fact]
    public void DecisionCoversTheBandTheChunkCrossingAndALongPrompt()
    {
        const int target = 8000;
        int legacy = target + MiniMaxH3SequenceBound.LegacyNonTargetAllowance;
        MiniMaxH3SequenceBound.EarlyBound Bound(int lower) => new(target, lower, lower + 5000, []);

        // Band: exact lies between the lower bound and the old allowance. The old length fits, so nothing refuses,
        // and a stage (b) that finds less free VRAM only warns.
        MiniMaxH3SequenceBound.EarlyDecision band = MiniMaxH3SequenceBound.DecideEarly(target, Bound(target + 20),
            static _ => true);
        Assert.False(band.Refuse);
        Assert.Equal(MiniMaxH3SequenceBound.ExactAction.Warn,
            MiniMaxH3SequenceBound.DecideExact(exactFits: false, band.LegacyRefuses));

        // Chunk crossing: the floor is not monotone at 8192 rows. A shorter, unchunked sequence that does not fit must
        // not refuse a request whose old, longer, chunked length did.
        Func<int, bool> chunkCheaper = static seq => seq >= MiniMaxH3ChunkPolicy.MinChunkableRows;
        Assert.True(legacy >= MiniMaxH3ChunkPolicy.MinChunkableRows);
        MiniMaxH3SequenceBound.EarlyDecision crossing =
            MiniMaxH3SequenceBound.DecideEarly(target, Bound(target + 20), chunkCheaper);
        Assert.False(crossing.Refuse);
        Assert.False(crossing.LegacyRefuses);

        // Old check refuses, the shorter lower bound fits: defer to the exact length, which may then refuse.
        MiniMaxH3SequenceBound.EarlyDecision deferred = MiniMaxH3SequenceBound.DecideEarly(target, Bound(target + 20),
            seq => seq < legacy);
        Assert.False(deferred.Refuse);
        Assert.True(deferred.LegacyRefuses);
        Assert.Equal(MiniMaxH3SequenceBound.ExactAction.Refuse,
            MiniMaxH3SequenceBound.DecideExact(exactFits: false, deferred.LegacyRefuses));

        // Long prompt: the lower bound exceeds the old allowance, so the refusal is the old check's own verdict.
        MiniMaxH3SequenceBound.EarlyDecision longPrompt = MiniMaxH3SequenceBound.DecideEarly(target,
            Bound(legacy + 900), seq => seq < legacy);
        Assert.True(longPrompt.Refuse);
        Assert.Equal(legacy, longPrompt.RefuseRows);

        // No bound (the metadata could not be sized): exactly the old check.
        Assert.True(MiniMaxH3SequenceBound.DecideEarly(target, null, static _ => false).Refuse);
        Assert.False(MiniMaxH3SequenceBound.DecideEarly(target, null, static _ => true).Refuse);
    }

    [Fact]
    public void ShapesIncludeOneThatCrossesTheChunkThresholdInsideTheOldAllowance()
    {
        Shape shape = Shapes().Single(s => s.Name == "near-8192 text");
        MiniMaxH3SequenceBound.EarlyBound early = Early(shape);
        Assert.True(early.LowerRows < MiniMaxH3ChunkPolicy.MinChunkableRows);
        Assert.True(early.TargetRows + MiniMaxH3SequenceBound.LegacyNonTargetAllowance
            >= MiniMaxH3ChunkPolicy.MinChunkableRows);
    }

    [Fact]
    public void WithoutConditioningTheEarlyBoundIsExact()
    {
        foreach (string name in new[] { "text", "long prompt", "empty prompt", "guided long negative", "driving audio" })
        {
            Shape shape = Shapes().Single(s => s.Name == name);
            MiniMaxH3SequenceBound.EarlyBound early = Early(shape);
            int exact = Exact(shape);
            Assert.True(early.Certain, name);
            Assert.Equal(exact, early.LowerRows);
            Assert.Equal(exact, early.UpperRows);
        }
    }

    [Fact]
    public void UncheckedAudioLengthIsReportedAsAnAssumption()
    {
        MiniMaxH3SequenceBound.EarlyBound early = Early(Shapes().Single(s => s.Name == "reference audio"));
        Assert.Contains(early.Assumptions, static a => a.Contains("length was not checked", StringComparison.Ordinal));
    }

    /// <summary>Fits-predicates over sequence length: plain thresholds across the whole range, and non-monotone ones
    /// where the chunked path past 8192 rows is cheaper than an unchunked sequence just below it.</summary>
    private static IEnumerable<Func<int, bool>> Predicates(int lo, int hi)
    {
        int step = Math.Max(1, (hi - lo) / 97);
        for (int t = lo - step; t <= hi + step; t += step)
        {
            int threshold = t;
            yield return seq => seq <= threshold;
            yield return seq => seq < MiniMaxH3ChunkPolicy.MinChunkableRows
                ? seq <= threshold - 300
                : seq <= threshold + 300;
        }
        yield return static _ => true;
        yield return static _ => false;
    }

    private static IEnumerable<Shape> Shapes()
    {
        const int w = 1344, h = 768, f = 124;
        ImageData Image(int iw, int ih) => new ImageData { Rgb = new byte[3], Width = iw, Height = ih };
        string longText = string.Concat(Enumerable.Repeat("a red fox crosses a frozen river under the aurora, ", 60));

        yield return new Shape("text", w, h, f, new VideoRequest { Prompt = "a fox in the snow" }, new Media());
        yield return new Shape("long prompt", w, h, f, new VideoRequest { Prompt = longText }, new Media());
        yield return new Shape("empty prompt", w, h, f, new VideoRequest { Prompt = "" }, new Media());
        yield return new Shape("guided long negative", w, h, f,
            new VideoRequest { Prompt = "a fox", NegativePrompt = longText }, new Media(), Guided: true);
        yield return new Shape("driving audio", w, h, f,
            new VideoRequest { Prompt = "a fox sings", VideoAudioReference = new AudioClip { Data = [1] } }, new Media());
        yield return new Shape("init and end frame", w, h, f,
            new VideoRequest { Prompt = "a fox", InitImage = Image(1920, 1080), VideoEndFrame = Image(640, 480) },
            new Media());

        Media guideMedia = new Media();
        VideoClip guideVideo = new VideoClip { Data = [2] };
        AudioClip guideAudio = new AudioClip { Data = [3] };
        guideMedia.Videos[guideVideo] = (40, 1280, 720);
        guideMedia.Audio[guideAudio] = 500;
        yield return new Shape("keyframes", w, h, f, new VideoRequest
        {
            Prompt = "a fox",
            InitImage = Image(1344, 768),
            Guides =
            [
                new VideoGuide { FrameIndex = 30, Image = Image(800, 600) },
                new VideoGuide { FrameIndex = 50, Video = guideVideo },
                new VideoGuide { FrameIndex = 10, Audio = guideAudio },
            ],
        }, guideMedia);

        yield return new Shape("reference images", w, h, f, new VideoRequest
        {
            Prompt = "<Picture 1> meets <Picture 2>",
            ReferenceImages = [Image(1024, 1024), Image(640, 480), Image(3000, 800)],
        }, new Media());

        foreach (VideoReferenceSizing sizing in new[] { VideoReferenceSizing.Native, VideoReferenceSizing.MatchTarget })
        {
            Media videoMedia = new Media();
            VideoClip clip = new VideoClip { Data = [4] };
            AudioClip soundtrack = new AudioClip { Data = [5] };
            videoMedia.Videos[clip] = (300, 1920, 1080);
            videoMedia.Audio[soundtrack] = MiniMaxH3Geometry.AudioLatentFrames(f) - 10;
            yield return new Shape($"reference video {sizing}", w, h, f, new VideoRequest
            {
                Prompt = "the fox from <Video 1>",
                ReferenceVideos = [new ReferenceVideo { Video = clip, Audio = soundtrack }],
                ReferenceSizing = sizing,
            }, videoMedia);
        }

        Media audioMedia = new Media();
        AudioClip a1 = new AudioClip { Data = [6] }, a2 = new AudioClip { Data = [7] };
        audioMedia.Audio[a1] = 80;
        audioMedia.Audio[a2] = 200;
        yield return new Shape("reference audio", w, h, f,
            new VideoRequest { Prompt = "a fox howls", ReferenceAudios = [a1, a2] }, audioMedia);

        Media mixedMedia = new Media();
        VideoClip mixedClip = new VideoClip { Data = [8] };
        AudioClip mixedAudio = new AudioClip { Data = [9] };
        mixedMedia.Videos[mixedClip] = (60, 1280, 720);
        mixedMedia.Audio[mixedAudio] = 120;
        yield return new Shape("mixed", w, h, f, new VideoRequest
        {
            Prompt = "<Picture 1> and <Video 1> share a scene with (a bright moon:1.2)",
            InitImage = Image(1280, 720),
            ReferenceImages = [Image(1024, 1024)],
            ReferenceVideos = [new ReferenceVideo { Video = mixedClip }],
            ReferenceAudios = [mixedAudio],
        }, mixedMedia, Guided: true);

        // 640x384x107f packs 8036 target rows: a short prompt stays under the 8192-row chunking threshold, while the
        // old 512-row allowance crosses it.
        yield return new Shape("near-8192 text", 640, 384, 107, new VideoRequest { Prompt = "a fox" }, new Media());
        yield return new Shape("near-8192 init image", 640, 384, 107,
            new VideoRequest { Prompt = "a fox", InitImage = Image(640, 384) }, new Media());
    }

    private static MiniMaxH3SequenceBound.EarlyBound Early(Shape shape) =>
        MiniMaxH3SequenceBound.Early(shape.Request, shape.Width, shape.Height, shape.Frames, shape.Guided, Text,
            Vision);

    private static int Text(string prompt, IReadOnlyList<MiniMaxH3TextEncoding.Condition>? conditions) =>
        MiniMaxH3TextEncoding.Build(Tokenizer, prompt, conditions).Length;

    private static int Vision(int height, int width) =>
        MiniMaxH3TextEncoder.VisionTokenCount(VisionConfig, height, width);

    /// <summary>The exact packed length, assembled the way GenerateOnce assembles keyframes, references and the text
    /// presentation, then measured by the pipeline's own layout factory.</summary>
    private static int Exact(Shape shape)
    {
        VideoRequest r = shape.Request;
        int w = shape.Width, h = shape.Height, f = shape.Frames;
        int targetAudioT = MiniMaxH3Geometry.AudioLatentFrames(f);
        int ratio = MiniMaxH3RecipePipeline.VaeSpatialRatio;

        SortedDictionary<int, (int Video, int Audio, bool Vision)> anchors = [];
        void Visual(int index, int latent, bool vision) =>
            anchors[index] = anchors.TryGetValue(index, out (int Video, int Audio, bool Vision) a) ? (latent, a.Audio, vision) : (latent, 0, vision);
        if (r.InitImage is not null) Visual(0, 1, true);
        if (r.VideoEndFrame is not null) Visual(f - 1, 1, true);
        foreach (VideoGuide guide in r.Guides ?? [])
        {
            int index = MiniMaxH3Masking.ResolveFrameIndex(guide.FrameIndex, f);
            if (guide.Image is not null) Visual(index, 1, false);
            if (guide.Video is not null)
            {
                int kept = MiniMaxH3Masking.GuideFrameCount(shape.Media.Videos[guide.Video].Frames);
                Visual(index, kept == 1 ? 1 : MiniMaxH3Geometry.VideoLatentFrames(kept), false);
            }
            if (guide.Audio is not null)
            {
                int keep = Math.Min(shape.Media.Audio[guide.Audio],
                    MiniMaxH3Masking.GuideAudioLatentFrames(targetAudioT, index));
                anchors[index] = anchors.TryGetValue(index, out (int Video, int Audio, bool Vision) a) ? (a.Video, keep, a.Vision) : (0, keep, false);
            }
        }
        List<MiniMaxH3Keyframe> keyframes = anchors.Select(static kv => new MiniMaxH3Keyframe
        {
            ResolvedFrameIndex = kv.Key, VideoLatentFrames = kv.Value.Video, AudioLatentFrames = kv.Value.Audio,
        }).ToList();
        List<MiniMaxH3TextEncoding.Condition> conditions = anchors.Values.Where(static a => a.Vision)
            .Select(_ => MiniMaxH3TextEncoding.Image(Vision(h, w))).ToList();

        VideoReferenceSizing sizing = r.ReferenceSizing ?? VideoReferenceSizing.Native;
        List<MiniMaxH3RefBlock> refs = [];
        foreach (ImageData image in r.ReferenceImages ?? [])
        {
            (int tw, int th) = MiniMaxH3RecipePipeline.ReferenceCanvas(image.Width, image.Height, w, h, sizing);
            refs.Add(new MiniMaxH3RefBlock { Kind = "image", LatentH = th / ratio, LatentW = tw / ratio });
            conditions.Add(MiniMaxH3TextEncoding.Image(Vision(th, tw)));
        }
        foreach (ReferenceVideo video in r.ReferenceVideos ?? [])
        {
            (int frames, int sw, int sh) = shape.Media.Videos[video.Video];
            (int kept, int cw, int ch) = MiniMaxH3RecipePipeline.ReferenceClipShape(frames, sw, sh, f, w, h, sizing);
            int soundtrackT = video.Audio is null ? 0 : shape.Media.Audio[video.Audio];
            refs.Add(new MiniMaxH3RefBlock
            {
                Kind = video.Audio is null ? "video" : "video_audio",
                LatentT = MiniMaxH3Geometry.VideoLatentFrames(kept),
                LatentH = ch / ratio,
                LatentW = cw / ratio,
                RefAudioT = soundtrackT,
            });
            if (video.Audio is not null) conditions.Add(MiniMaxH3TextEncoding.Audio());
            conditions.Add(MiniMaxH3TextEncoding.Video(MiniMaxH3Geometry.RefVideoSampleIndices(kept).Count,
                Vision(ch, cw)));
        }
        foreach (AudioClip clip in r.ReferenceAudios ?? [])
        {
            refs.Add(new MiniMaxH3RefBlock { Kind = "audio", RefAudioT = shape.Media.Audio[clip] });
            conditions.Add(MiniMaxH3TextEncoding.Audio());
        }

        MiniMaxH3GenerationRequest inner = new MiniMaxH3GenerationRequest
        {
            Width = w,
            Height = h,
            LatentFrames = MiniMaxH3Geometry.VideoLatentFrames(f),
            AudioLatentFrames = targetAudioT,
            FrameCount = f,
            Keyframes = keyframes.Count == 0 ? null : keyframes,
            Refs = refs.Count == 0 ? null : refs,

        };
        int? negative = shape.Guided ? Text(MiniMaxH3RecipePipeline.NegativePromptText(r.NegativePrompt), null) : null;
        return MiniMaxH3SequenceBound.Exact(inner, Text(r.Prompt, conditions.Count == 0 ? null : conditions), negative);
    }
}
