using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Parity;

/// <summary>Open Vision Banana's instance-segmentation post-processing and the OpenCV ports under it, against
/// <c>tests/python-reference/dump_ovb_instances.py</c>: real cv2.grabCut / cv2.kmeans (OpenCV 4.10.0), scipy 1.15.3 labelling and
/// feature transform, driven by a transcription of the release's evaluator. The inputs are SYNTHETIC (a drawn photo and a drawn
/// painted answer), so these pin the post-processing, not a model run.</summary>
public sealed class OvbInstanceParityTests(ITestOutputHelper output)
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "ovb_instances");
    private static readonly (byte R, byte G, byte B)[] Pool = OvbPrompts.InstanceColors.Select(e => (e.R, e.G, e.B)).ToArray();

    private const int Width = 64, Height = 48, GenerationWidth = 48, GenerationHeight = 36;

    [Fact]
    public void ThePromptsAndThePoolMatchTheReference()
    {
        using JsonDocument meta = Meta();
        JsonElement prompts = meta.RootElement.GetProperty("prompts");
        for (int t = 0; t < 4; t++)
            Assert.Equal(prompts.GetProperty($"car/{t}").GetString(), OvbPrompts.InstanceSegmentation("car", t));
        Assert.Equal(prompts.GetProperty("driver's seat/2").GetString(), OvbPrompts.InstanceSegmentation("driver's seat", 2));
        JsonElement[] pool = meta.RootElement.GetProperty("pool").EnumerateArray().ToArray();
        Assert.Equal(pool.Length, OvbPrompts.InstanceColors.Count);
        for (int i = 0; i < pool.Length; i++)
        {
            OvbLegendEntry entry = OvbPrompts.InstanceColors[i];
            int[] rgb = pool[i].GetProperty("rgb").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            Assert.Equal(pool[i].GetProperty("name").GetString(), entry.Name);
            Assert.Equal(rgb, new int[] { entry.R, entry.G, entry.B });
        }
    }

    [Fact]
    public void SnapAndNearestResizeMatchTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        byte[] snapped = OvbInstances.Snap(Bytes(reference, "raw"), GenerationWidth, GenerationHeight, Pool);

        Assert.Equal(Bytes(reference, "snapped"), snapped);
        Assert.Equal(Bytes(reference, "decoded_up"), OvbDecoder.NearestResize(snapped, GenerationWidth, GenerationHeight, Width, Height));
    }

    /// <summary>PIL's NEAREST resize at ratios that are not powers of two, where its accumulated step and <c>(x + 0.5) * step</c>
    /// disagree on some pixels.</summary>
    [Theory]
    [InlineData("nearest_up", 7, 472)]
    [InlineData("nearest_down", 5, 290)]
    [InlineData("nearest_same_rows", 9, 464)]
    public void NearestResizeMatchesPil(string name, int width, int height)
    {
        using SafeTensorsLoader reference = Reference();

        Assert.Equal(Bytes(reference, name), OvbDecoder.NearestResize(Bytes(reference, "nearest_src"), 6, 464, width, height));
    }

    /// <summary>A colour exactly between two targets snaps to the earlier one here; cKDTree does not follow target order. The fixture
    /// lists every such tie of the pool with cKDTree's choice, so the disagreement is counted rather than hidden.</summary>
    [Fact]
    public void ExactSnapTiesGoToTheEarlierTarget()
    {
        using JsonDocument meta = Meta();
        int agree = 0, total = 0;
        foreach (JsonElement tie in meta.RootElement.GetProperty("ties").EnumerateArray())
        {
            int[] rgb = tie.GetProperty("rgb").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            int[] tied = tie.GetProperty("tied").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            byte[] snapped = OvbInstances.Snap([(byte)rgb[0], (byte)rgb[1], (byte)rgb[2]], 1, 1, Pool);
            (byte, byte, byte) expected = tied[0] == 0 ? ((byte)0, (byte)0, (byte)0) : Pool[tied[0] - 1];
            Assert.Equal(expected, (snapped[0], snapped[1], snapped[2]));
            agree += tie.GetProperty("cKDTree").GetInt32() == tied[0] ? 1 : 0;
            total++;
        }
        output.WriteLine($"cKDTree chose the earlier target in {agree} of {total} exact ties.");
        Assert.True(total > 0);
    }

    [Fact]
    public void DecodingMatchesTheReferenceInstancesAndOrder()
    {
        using SafeTensorsLoader reference = Reference();

        List<byte[]> masks = OvbInstances.Decode(Bytes(reference, "decoded_up"), Width, Height);

        AssertMasks(reference, "decoded", masks);
    }

    [Fact]
    public void LabellingAndTheFeatureTransformMatchScipy()
    {
        using SafeTensorsLoader reference = Reference();
        byte[] pattern = Bytes(reference, "edt_pattern");
        const int w = 11, h = 9;
        int[] keys = pattern.Select(v => v != 0 ? 0 : -1).ToArray();
        int[] labels = new int[pattern.Length], rows = new int[pattern.Length], columns = new int[pattern.Length];

        BinaryMasks.Label(keys, w, h, eightConnected: true, labels);
        BinaryMasks.NearestFeature(pattern, w, h, rows, columns);

        Assert.Equal(Ints(reference, "label_pattern"), labels);
        Assert.Equal(Ints(reference, "edt_fy"), rows);
        Assert.Equal(Ints(reference, "edt_fx"), columns);
    }

    [Fact]
    public void TheGapFillMatchesTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        List<byte[]> decoded = Stack(reference, "decoded");
        byte[] rawUp = OvbDecoder.NearestResize(Bytes(reference, "raw"), GenerationWidth, GenerationHeight, Width, Height);
        byte[] features = new byte[Width * Height];
        foreach (byte[] mask in decoded)
            for (int p = 0; p < mask.Length; p++) features[p] |= mask[p];
        int[] rows = new int[features.Length], columns = new int[features.Length];

        BinaryMasks.NearestFeature(features, Width, Height, rows, columns);
        List<byte[]> filled = OvbInstances.FillGaps(rawUp, Width, Height, decoded);

        Assert.Equal(Ints(reference, "feature_y"), rows);
        Assert.Equal(Ints(reference, "feature_x"), columns);
        AssertMasks(reference, "filled", filled);
        Assert.True(filled.Sum(m => m.Sum(v => v)) > decoded.Sum(m => m.Sum(v => v)), "the fixture's gaps are filled");
    }

    [Fact]
    public void TheTrimapsMatchTheReference()
    {
        using SafeTensorsLoader reference = Reference();
        List<byte[]> filled = Stack(reference, "filled");
        for (int k = 0; k < filled.Count; k++)
        {
            (byte[] Trimap, int Y0, int Y1, int X0, int X1)? trimap = OvbInstances.Trimap(filled[k], Width, Height);
            if (!reference.Descriptors.ContainsKey($"inst{k}_box"))
            {
                Assert.Null(trimap);
                continue;
            }
            Assert.NotNull(trimap);
            Assert.Equal(Ints(reference, $"inst{k}_box"), new[] { trimap.Value.Y0, trimap.Value.Y1, trimap.Value.X0, trimap.Value.X1 });
            Assert.Equal(Bytes(reference, $"inst{k}_trimap"), trimap.Value.Trimap);
        }
    }

    /// <summary>cv2.kmeans as initGMMs calls it, on the first refined instance's background and foreground samples (BGR).</summary>
    [Fact]
    public void KMeansPlusPlusMatchesOpenCvBitForBit()
    {
        using SafeTensorsLoader reference = Reference();
        int k = Ints(reference, "km_instance")[0];
        (float[] background, float[] foreground) = Samples(reference, k);
        OpenCvRng rng = new(0);
        int[] bgdLabels = new int[background.Length / 3], fgdLabels = new int[foreground.Length / 3];
        float[] bgdCenters = new float[15], fgdCenters = new float[15];

        double bgdCompactness = OpenCvKMeans.Cluster(background, 3, 5, 10, rng, bgdLabels, bgdCenters);
        double fgdCompactness = OpenCvKMeans.Cluster(foreground, 3, 5, 10, rng, fgdLabels, fgdCenters);

        Assert.Equal(Ints(reference, "km_bgd_labels"), bgdLabels);
        Assert.Equal(Ints(reference, "km_fgd_labels"), fgdLabels);
        Assert.Equal(Floats(reference, "km_bgd_centers"), bgdCenters);
        Assert.Equal(Floats(reference, "km_fgd_centers"), fgdCenters);
        double[] compactness = Doubles(reference, "km_compactness");
        // cv::sum adds the per-sample distances in its own order; the labels and centres above are the bit-exact part.
        Assert.Equal(compactness[0], bgdCompactness, 1e-9 * compactness[0]);
        Assert.Equal(compactness[1], fgdCompactness, 1e-9 * compactness[1]);
    }

    /// <summary>Each refined instance's mask and both colour models after GrabCut's first and second iteration, with the RNG
    /// carried across instances as the release seeds it once per image.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void GrabCutStagesMatchOpenCv(int iterations)
    {
        using SafeTensorsLoader reference = Reference();
        List<byte[]> filled = Stack(reference, "filled");
        byte[] photo = Bytes(reference, "photo");
        OpenCvRng rng = new(0);
        double worst = 0;
        for (int k = 0; k < filled.Count; k++)
        {
            if (!reference.Descriptors.ContainsKey($"inst{k}_box"))
                continue;
            (byte[] Trimap, int Y0, int Y1, int X0, int X1) t = OvbInstances.Trimap(filled[k], Width, Height)!.Value;
            int cw = t.X1 - t.X0, ch = t.Y1 - t.Y0;
            byte[] bgr = Crop(photo, t.Y0, t.X0, cw, ch);
            byte[] gc = t.Trimap;
            double[] bgd = new double[OpenCvGrabCut.ModelLength], fgd = new double[OpenCvGrabCut.ModelLength];

            Assert.True(OpenCvGrabCut.Segment(bgr, cw, ch, gc, iterations, rng, bgd, fgd));

            Assert.Equal(Bytes(reference, $"inst{k}_gc{iterations}"), gc);
            double[] expectedBgd = Doubles(reference, $"inst{k}_bgd{iterations}"), expectedFgd = Doubles(reference, $"inst{k}_fgd{iterations}");
            for (int i = 0; i < OpenCvGrabCut.ModelLength; i++)
                worst = Math.Max(worst, Math.Max(Math.Abs(expectedBgd[i] - bgd[i]), Math.Abs(expectedFgd[i] - fgd[i])));
            Assert.Equal(expectedBgd, bgd);
            Assert.Equal(expectedFgd, fgd);
        }
        output.WriteLine($"largest model difference after {iterations} iteration(s): {worst:G3}");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(12345)]
    public void ThePipelineMatchesTheReferenceEndToEnd(int seed)
    {
        using SafeTensorsLoader reference = Reference();

        List<byte[]> masks = OvbInstances.Run(Bytes(reference, "raw"), GenerationWidth, GenerationHeight, Bytes(reference, "photo"), Width, Height,
            Pool, seed);

        AssertMasks(reference, $"final_seed{seed}", masks);
    }

    /// <summary>The perception route: the generator receives the instance prompt and the photo as the reference, and its picture
    /// decodes to the reference masks, which come back as 0/255 masks with one labelled detection each.</summary>
    [Fact]
    public async Task ThePerceptionRouteDecodesTheGeneratedPicture()
    {
        using SafeTensorsLoader reference = Reference();
        ImageData photo = new() { Rgb = Bytes(reference, "photo"), Width = Width, Height = Height };
        ImageRequest? seen = null;
        Task<ImageResult> Generate(ImageRequest request, CancellationToken cancel)
        {
            seen = request;
            return Task.FromResult(new ImageResult { Rgb = Bytes(reference, "raw"), Width = GenerationWidth, Height = GenerationHeight, Seed = 0 });
        }

        OvbInstanceSegmentation result = await OvbPerception.InstancesAsync(Generate, photo, "car", 0, CancellationToken.None);
        VisionResult vision = OvbPerception.ToVisionResult(result);

        Assert.Equal(OvbPrompts.InstanceSegmentation("car"), seen!.Prompt);
        Assert.Same(photo, seen.Img2Img!.InitImage);
        AssertMasks(reference, "final_seed0", result.Masks.ToList());
        Assert.Equal(result.Masks.Count, vision.Masks!.Count);
        Assert.Equal(result.Masks.Count, vision.Detections!.Count);
        for (int k = 0; k < result.Masks.Count; k++)
        {
            Detection d = vision.Detections[k];
            Assert.Equal("car", d.Label);
            int[] set = Enumerable.Range(0, Width * Height).Where(p => result.Masks[k][p] != 0).ToArray();
            Assert.Equal(set.Min(p => p % Width), d.X);
            Assert.Equal(set.Min(p => p / Width), d.Y);
            Assert.Equal(set.Max(p => p % Width) - d.X + 1, d.Width);
            Assert.Equal(set.Max(p => p / Width) - d.Y + 1, d.Height);
            Assert.Equal(set.Length, vision.Masks[k].Rgb.Count(v => v == 255) / 3);
        }
    }

    public static TheoryData<OvbInstanceSettings> InvalidSettings => new()
    {
        new OvbInstanceSettings { Tau = 0.5 },
        new OvbInstanceSettings { Tau = double.PositiveInfinity },
        new OvbInstanceSettings { ThetaSize = 1.5 },
        new OvbInstanceSettings { ThetaErosion = -0.1 },
        new OvbInstanceSettings { Gamma = 0 },
        new OvbInstanceSettings { Gamma = double.NaN },
        new OvbInstanceSettings { GapFillRadius = -1 },
        new OvbInstanceSettings { GapFillThreshold = double.NaN },
        new OvbInstanceSettings { GrabCutIterations = 0 },
        new OvbInstanceSettings { GrabCutRadius = 0 },
        new OvbInstanceSettings { GrabCutCropMargin = -1 },
        new OvbInstanceSettings { GrabCutRingScale = 0 },
        new OvbInstanceSettings { GrabCutMinAreaRatio = 1.1 },
    };

    [Theory]
    [MemberData(nameof(InvalidSettings))]
    public void SettingsOutsideTheReleaseRangesAreRefused(OvbInstanceSettings settings)
    {
        byte[] black = new byte[8 * 8 * 3];

        Assert.Throws<ArgumentOutOfRangeException>(() => OvbInstances.Run(black, 8, 8, black, 8, 8, Pool, 0, settings));
        Assert.Throws<ArgumentOutOfRangeException>(() => OvbInstances.Decode(black, 8, 8, settings));
        OvbInstanceSettings.Release.Validate();
        Assert.Empty(OvbInstances.Run(black, 8, 8, black, 8, 8, Pool, 0, new OvbInstanceSettings { Gamma = double.PositiveInfinity }));
    }

    [Theory]
    [InlineData("")]
    [InlineData("a{b")]
    [InlineData("say \"hi\"")]
    public void APhraseThatWouldBreakThePromptIsRefused(string phrase) =>
        Assert.Throws<ArgumentException>(() => OvbPrompts.InstanceSegmentation(phrase));

    /// <summary>The 1024x768 integer-formula case the dumper times (<c>--large</c>, gitignored): per-instance IoU and differing pixels
    /// against OpenCV, and the C# time for the same post-processing.</summary>
    [OvbReferenceFact("ovb_instances_large")]
    [Trait("Category", "Integration")]
    public void TheLargeCaseMatchesOpenCvAndIsTimed()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(OvbReferenceFactAttribute.Require("ovb_instances_large"));
        (byte[] photo, byte[] raw) = LargeCase(1024, 768);
        List<byte[]> masks = OvbInstances.Run(raw, 1024, 768, photo, 1024, 768, Pool, 0);
        List<byte[]> expected = Stack(reference, "final_seed0");

        Assert.Equal(expected.Count, masks.Count);
        long differing = 0;
        for (int k = 0; k < masks.Count; k++)
        {
            long inter = 0, union = 0, diff = 0;
            for (int p = 0; p < masks[k].Length; p++)
            {
                bool a = masks[k][p] != 0, b = expected[k][p] != 0;
                inter += a && b ? 1 : 0;
                union += a || b ? 1 : 0;
                diff += a != b ? 1 : 0;
            }
            differing += diff;
            output.WriteLine($"instance {k}: IoU {(union == 0 ? 1 : inter / (double)union):F6}, differing pixels {diff}");
        }
        Assert.Equal(0, differing);

        Stopwatch watch = new();
        List<double> runs = [];
        for (int i = 0; i < 5; i++)
        {
            watch.Restart();
            OvbInstances.Run(raw, 1024, 768, photo, 1024, 768, Pool, 0);
            runs.Add(watch.Elapsed.TotalMilliseconds);
        }
        runs.Sort();
        output.WriteLine($"C# post-processing 1024x768: median {runs[2]:F1} ms (min {runs[0]:F1}, max {runs[4]:F1})");

        // The release's stages, timed alone (median of 5) to set beside the dumper's per-stage numbers.
        double snap = Median(() => OvbInstances.Snap(raw, 1024, 768, Pool));
        byte[] snapped = OvbInstances.Snap(raw, 1024, 768, Pool);
        double decode = Median(() => OvbInstances.Decode(OvbDecoder.NearestResize(snapped, 1024, 768, 1024, 768), 1024, 768));
        List<byte[]> decoded = OvbInstances.Decode(snapped, 1024, 768);
        double gapfill = Median(() => OvbInstances.FillGaps(OvbDecoder.NearestResize(raw, 1024, 768, 1024, 768), 1024, 768, decoded));
        List<byte[]> filled = OvbInstances.FillGaps(raw, 1024, 768, decoded);
        double grabcut = Median(() => OvbInstances.RefineGrabCut(photo, 1024, 768, filled, new OpenCvRng(0)));
        output.WriteLine($"C# stages (ms): snap {snap:F1}, decode {decode:F1}, gapfill {gapfill:F1}, grabcut {grabcut:F1}");
    }

    /// <summary>Random synthetic scenes from the dumper's <c>--sweep</c> (sizes 60-200 px, 2-9 instances, generation at the photo's
    /// size or smaller, random GrabCut seeds): the end-to-end masks against OpenCV, counted rather than stopped at the first miss.</summary>
    [OvbReferenceFact("ovb_instances_sweep")]
    [Trait("Category", "Integration")]
    public void RandomScenesMatchOpenCv() => RandomScenes("ovb_instances_sweep", 0);

    /// <summary>The same scenes with the generated pixels that sit exactly between two snap targets left in place (the dumper's
    /// <c>--sweep-keep-ties</c>). Those snap to the earlier target here and to cKDTree's pick in the reference; the bound is
    /// the measured difference (recorded in the PR).</summary>
    [OvbReferenceFact("ovb_instances_sweep_ties")]
    [Trait("Category", "Integration")]
    public void RandomScenesWithSnapTiesStillMatch() => RandomScenes("ovb_instances_sweep_ties", 0);

    private void RandomScenes(string folder, long allowedDiffering)
    {
        string path = OvbReferenceFactAttribute.Require(folder);
        using SafeTensorsLoader reference = new();
        reference.Load(path);
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!, "meta.json")));
        int cases = 0, instances = 0, countMismatches = 0;
        long differing = 0;
        double worstIou = 1;
        int i = 0;
        foreach (JsonElement c in meta.RootElement.GetProperty("cases").EnumerateArray())
        {
            int w = c.GetProperty("width").GetInt32(), h = c.GetProperty("height").GetInt32();
            int gw = c.GetProperty("generationWidth").GetInt32(), gh = c.GetProperty("generationHeight").GetInt32();
            List<byte[]> masks = OvbInstances.Run(Bytes(reference, $"case{i}_raw"), gw, gh, Bytes(reference, $"case{i}_photo"), w, h, Pool,
                c.GetProperty("seed").GetInt32());
            List<byte[]> expected = Stack(reference, $"case{i}_final");
            cases++;
            if (expected.Count != masks.Count)
            {
                countMismatches++;
                i++;
                continue;
            }
            for (int k = 0; k < masks.Count; k++)
            {
                long inter = 0, union = 0, diff = 0;
                for (int p = 0; p < masks[k].Length; p++)
                {
                    bool a = masks[k][p] != 0, b = expected[k][p] != 0;
                    inter += a && b ? 1 : 0;
                    union += a || b ? 1 : 0;
                    diff += a != b ? 1 : 0;
                }
                if (diff > 0)
                    output.WriteLine($"case {i} instance {k}: {diff} differing pixels, IoU {inter / (double)union:F6}");
                differing += diff;
                worstIou = Math.Min(worstIou, union == 0 ? 1 : inter / (double)union);
                instances++;
            }
            i++;
        }
        output.WriteLine($"{cases} scenes, {instances} instances: {countMismatches} instance-count mismatches, {differing} differing pixels, "
            + $"worst IoU {worstIou:F6}");
        int listed = meta.RootElement.GetProperty("cases").GetArrayLength();
        Assert.True(listed > 0, $"{folder}/meta.json lists no scenes.");
        Assert.Equal(listed, cases);
        Assert.Equal(listed, reference.Descriptors.Keys.Count(name => name.EndsWith("_final", StringComparison.Ordinal)));
        Assert.Equal(meta.RootElement.GetProperty("cases").EnumerateArray().Sum(c => c.GetProperty("instances").GetInt32()), instances);
        Assert.Equal(0, countMismatches);
        Assert.True(differing <= allowedDiffering, $"{differing} differing pixels, measured bound {allowedDiffering}");
    }

    private static double Median(Action run)
    {
        run();
        double[] times = new double[5];
        Stopwatch watch = new();
        for (int i = 0; i < times.Length; i++)
        {
            watch.Restart();
            run();
            times[i] = watch.Elapsed.TotalMilliseconds;
        }
        Array.Sort(times);
        return times[2];
    }

    /// <summary>The dumper's <c>large_case</c>, integer for integer.</summary>
    internal static (byte[] Photo, byte[] Raw) LargeCase(int width, int height)
    {
        (int Cx, int Cy, int Rx, int Ry)[] objects = [(180, 200, 120, 90), (520, 180, 150, 110), (840, 260, 110, 160), (300, 560, 160, 120),
            (700, 600, 200, 100), (930, 680, 60, 50)];
        (int R, int G, int B)[] colours = [(200, 60, 50), (60, 170, 80), (230, 210, 60), (90, 80, 200), (190, 190, 205), (40, 40, 40)];
        int[] photo = new int[width * height * 3], raw = new int[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int p = (y * width + x) * 3, b = (((x * 3 + y * 5) >> 3) & 63) + 60;
                (photo[p], photo[p + 1], photo[p + 2]) = (b + x * y % 23, b + 30 + x % 17, b + 50 + y % 19);
                (raw[p], raw[p + 1], raw[p + 2]) = ((x * 13 + y * 7) % 9, (x * 5 + y * 11) % 9, (x * 7 + y * 3) % 9);
                for (int k = 0; k < objects.Length; k++)
                {
                    (int cx, int cy, int rx, int ry) = objects[k];
                    if ((long)(x - cx) * (x - cx) * ry * ry + (long)(y - cy) * (y - cy) * rx * rx <= (long)rx * rx * ry * ry)
                    {
                        int jitter = (x * 7 + y * 11) % 21 - 10;
                        (photo[p], photo[p + 1], photo[p + 2]) = (colours[k].R + jitter, colours[k].G + jitter, colours[k].B + jitter);
                    }
                    int px = cx + 3, py = cy - 2, prx = rx - 1, pry = ry - 1;
                    if ((long)(x - px) * (x - px) * pry * pry + (long)(y - py) * (y - py) * prx * prx <= (long)prx * prx * pry * pry)
                    {
                        int jitter = (x + y) % 7 - 3;
                        (raw[p], raw[p + 1], raw[p + 2]) = (Pool[k].R + jitter, Pool[k].G + jitter, Pool[k].B + jitter);
                    }
                }
            }
        }
        return (photo.Select(v => (byte)Math.Clamp(v, 0, 255)).ToArray(), raw.Select(v => (byte)Math.Clamp(v, 0, 255)).ToArray());
    }

    private static (float[] Background, float[] Foreground) Samples(SafeTensorsLoader reference, int k)
    {
        int[] box = Ints(reference, $"inst{k}_box");
        int cw = box[3] - box[2], ch = box[1] - box[0];
        byte[] bgr = Crop(Bytes(reference, "photo"), box[0], box[2], cw, ch);
        byte[] trimap = Bytes(reference, $"inst{k}_trimap");
        List<float> background = [], foreground = [];
        for (int p = 0; p < trimap.Length; p++)
        {
            List<float> target = trimap[p] is OpenCvGrabCut.Background or OpenCvGrabCut.ProbableBackground ? background : foreground;
            target.Add(bgr[p * 3]);
            target.Add(bgr[p * 3 + 1]);
            target.Add(bgr[p * 3 + 2]);
        }
        return (background.ToArray(), foreground.ToArray());
    }

    private static byte[] Crop(byte[] rgb, int y0, int x0, int cw, int ch)
    {
        byte[] bgr = new byte[cw * ch * 3];
        for (int y = 0; y < ch; y++)
        {
            for (int x = 0; x < cw; x++)
            {
                int s = ((y + y0) * Width + x + x0) * 3, d = (y * cw + x) * 3;
                (bgr[d], bgr[d + 1], bgr[d + 2]) = (rgb[s + 2], rgb[s + 1], rgb[s]);
            }
        }
        return bgr;
    }

    private static void AssertMasks(SafeTensorsLoader reference, string name, List<byte[]> masks)
    {
        List<byte[]> expected = Stack(reference, name);
        Assert.Equal(expected.Count, masks.Count);
        for (int k = 0; k < expected.Count; k++)
        {
            int differing = expected[k].Zip(masks[k]).Count(z => z.First != z.Second);
            Assert.True(differing == 0, $"{name}: instance {k} differs in {differing} pixels");
        }
    }

    private static List<byte[]> Stack(SafeTensorsLoader reference, string name)
    {
        using Tensor tensor = reference.GetTensor(name);
        int count = (int)tensor.Shape[0], plane = (int)(tensor.Shape[1] * tensor.Shape[2]);
        byte[] all = tensor.AsReadOnlySpan<byte>().ToArray();
        return Enumerable.Range(0, count).Select(k => all.AsSpan(k * plane, plane).ToArray()).ToList();
    }

    private static JsonDocument Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "meta.json")));

    private static SafeTensorsLoader Reference()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "reference.safetensors"));
        return loader;
    }

    private static byte[] Bytes(SafeTensorsLoader reference, string name)
    {
        using Tensor tensor = reference.GetTensor(name);
        return tensor.AsReadOnlySpan<byte>().ToArray();
    }

    private static int[] Ints(SafeTensorsLoader reference, string name)
    {
        using Tensor tensor = reference.GetTensor(name);
        return tensor.AsReadOnlySpan<int>().ToArray();
    }

    private static float[] Floats(SafeTensorsLoader reference, string name)
    {
        using Tensor tensor = reference.GetTensor(name);
        return tensor.AsReadOnlySpan<float>().ToArray();
    }

    private static double[] Doubles(SafeTensorsLoader reference, string name)
    {
        using Tensor tensor = reference.GetTensor(name);
        return tensor.AsReadOnlySpan<double>().ToArray();
    }
}

/// <summary>Runs only where one of the dumper's gitignored references exists (<c>tests/python-reference/&lt;folder&gt;</c>, written by
/// <c>dump_ovb_instances.py --large</c> or <c>--sweep</c>). With <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it runs anyway, so a
/// missing reference fails the test instead of skipping it.</summary>
internal sealed class OvbReferenceFactAttribute : FactAttribute
{
    public OvbReferenceFactAttribute(string folder)
    {
        if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1")
            return;
        if (Find(folder) is null)
            Skip = $"SKIPPED: tests/python-reference/{folder}/reference.safetensors is missing; run dump_ovb_instances.py.";
    }

    /// <summary>The reference's path, or a failure naming the missing file.</summary>
    public static string Require(string folder) =>
        Find(folder) ?? throw new FileNotFoundException(
            $"tests/python-reference/{folder}/reference.safetensors is missing; run dump_ovb_instances.py (HARTSY_REQUIRE_REAL_WEIGHTS=1).");

    public static string? Find(string folder)
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "tests", "python-reference", folder, "reference.safetensors");
            if (File.Exists(candidate))
                return candidate;
        }
        return null;
    }
}
