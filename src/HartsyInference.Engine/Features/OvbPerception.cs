using HartsyInference.Core.Imaging;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.Engine.Variants;
using HartsyInference.Engine.Registry;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision;
using HartsyInference.Engine.Vision.OpenVisionBanana;

namespace HartsyInference.Engine.Features;

/// <summary>A semantic segmentation by Open Vision Banana: one label per source pixel (an index into <see cref="Classes"/>, or
/// <see cref="OvbDecoder.Ignore"/> for background). <see cref="Agreement"/> is the winner's share among the legend draws that did
/// not abstain on that pixel (0 where all did): a stability diagnostic, not a probability. <see cref="Painted"/> is the FIRST
/// draw's picture at the photo's size and <see cref="PaintedLegend"/> the colours that draw was asked to use, so a caller can read
/// the picture back; with several draws it is one of them, not the voted <see cref="Labels"/>.</summary>
public sealed record OvbSegmentation(IReadOnlyList<string> Classes, byte[] Labels, float[] Agreement, int Width, int Height,
    ImageData Painted, IReadOnlyList<OvbLegendEntry> PaintedLegend);

/// <summary>An instance segmentation by Open Vision Banana: one 0/1 mask per instance of <see cref="Phrase"/> at the photo's size, in
/// the release decoder's order. <see cref="Painted"/> is the generated picture resized to the photo by nearest neighbour.</summary>
public sealed record OvbInstanceSegmentation(string Phrase, IReadOnlyList<byte[]> Masks, int Width, int Height, ImageData Painted);

/// <summary>A relative inverse-depth map in <c>[0, 1]</c>, closer is larger, one value per source pixel, row-major.</summary>
public sealed record OvbDepth(float[] InverseDepth, int Width, int Height, ImageData Painted);

/// <summary>Camera-space unit normals <c>[height, width, 3]</c> (x right, y up, z toward the camera) with a validity mask.</summary>
public sealed record OvbNormals(float[] Normals, bool[] Valid, int Width, int Height, ImageData Painted);

/// <summary>Open Vision Banana as a perception model: builds the task prompt, runs the engine's image path with the photo as the
/// reference, and decodes the painted answer at the photo's own size. It adds no model code: the FLUX.2 reference-edit recipe
/// does the generation, and <see cref="OvbDecoder"/> reads the picture. The generate delegate is the engine's image service,
/// so a caller can substitute any source of pictures (the tests do).</summary>
public static class OvbPerception
{
    /// <summary>The release's sampling seed, so a run is repeatable.</summary>
    public const int Seed = 0;

    /// <summary>Whether <paramref name="spec"/> is Open Vision Banana: one of its catalog entries, or a checkpoint given by path whose
    /// file is FLUX.2 and resolves to an OVB variant (by its release's merge manifest or its name), whatever the requested id. A
    /// vision request given only <c>--model-path</c> keeps the default <c>-m clip</c>, so the file decides, not the id.</summary>
    public static bool Handles(ModelSpec spec) => VariantIdOf(spec) is not null;

    /// <summary>The OVB variant id <paramref name="spec"/> runs as, or null when it is not Open Vision Banana.</summary>
    internal static string? VariantIdOf(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        if (spec.Catalog?.Id is "open-vision-banana-4b" or "open-vision-banana-9b")
            return spec.Catalog.Id;
        string? path = spec.LocalPath;
        if (spec.Modality is not (Modality.Vision or Modality.Image) || string.IsNullOrEmpty(path))
            return null;
        // Only a checkpoint the FLUX.2 probe can read: a .safetensors file or a folder. An annotator's .pth or .onnx given by path
        // never reaches the architecture sniff, which would refuse it.
        bool safetensors = File.Exists(path) && string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase);
        if (!safetensors && !Directory.Exists(path))
            return null;
        try
        {
            if (PipelineFactory.DetectArchitecture(path) != ModelArchitecture.Flux2)
                return null;
            // An image spec's own hints (a SwarmUI class id) still apply; a vision spec's requested id names another model.
            IReadOnlyList<string?> hints = spec.Modality == Modality.Image ? RecipeResolution.HintsFor(spec) : [];
            ResolvedModelVariant variant = ModelVariantResolver.Resolve(Flux2Variants.Catalog, new ModelVariantEvidence(path, hints));
            return Flux2Variants.IsOpenVisionBanana(variant) ? variant.Id : null;
        }
        catch (Exception ex) when (ex is UnsupportedModelException or IOException or UnauthorizedAccessException or InvalidOperationException
            or NotSupportedException or ArgumentException or InvalidDataException)
        {
            Logs.Debug($"[Open Vision Banana] '{path}' is not routed to the perception tasks: {ex.Message}");
            return null;
        }
    }

    /// <summary>The image spec a perception task generates with: <paramref name="spec"/> as an image request, and for a checkpoint
    /// given by path the OVB catalog entry its variant is, so its side models and defaults are the release's.</summary>
    internal static ModelSpec ImageSpecFor(ModelSpec spec)
    {
        string id = VariantIdOf(spec) ?? throw new ArgumentException($"'{spec.Requested}' is not an Open Vision Banana model.", nameof(spec));
        if (spec.Catalog?.Id == id)
            return spec with { Modality = Modality.Image };
        return spec with { Modality = Modality.Image, Requested = id, Catalog = ModelCatalog.Find(id), Variant = id };
    }

    /// <summary>Semantic segmentation of <paramref name="image"/> into <paramref name="classes"/>. <paramref name="legends"/> above
    /// one runs that many generations under different colour legends and votes per pixel (legend ensembling, which the paper
    /// reports as the largest test-time gain); each costs a full generation.</summary>
    public static async Task<OvbSegmentation> SegmentAsync(InferenceEngine engine, ModelSpec spec, ImageData image,
        IReadOnlyList<string> classes, int legends, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        RequireHandled(spec);
        return await SegmentAsync(Generator(engine, spec), image, classes, legends, Seed, OvbSemsegStyle.Quickstart, cancel).ConfigureAwait(false);
    }

    /// <summary>Segmentation through any picture source (<paramref name="generate"/>).</summary>
    public static async Task<OvbSegmentation> SegmentAsync(Func<ImageRequest, CancellationToken, Task<ImageResult>> generate,
        ImageData image, IReadOnlyList<string> classes, int legends, int seed, OvbSemsegStyle style, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(generate);
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(classes);
        int maxClasses = Math.Min(OvbPalette.Count, OvbDecoder.Ignore - 1);
        if (classes.Count < 1 || classes.Count > maxClasses)
            throw new ArgumentOutOfRangeException(nameof(classes), classes.Count, $"Name between 1 and {maxClasses} classes: the legend draws distinct colours from a {OvbPalette.Count}-colour palette.");
        if (legends is < 1 or > 32)
            throw new ArgumentOutOfRangeException(nameof(legends), legends, "Legend draws are 1 to 32.");
        List<byte[]> maps = new(legends);
        ImageData? first = null;
        IReadOnlyList<OvbLegendEntry>? firstLegend = null;
        for (int draw = 0; draw < legends; draw++)
        {
            cancel.ThrowIfCancellationRequested();
            IReadOnlyList<OvbLegendEntry> legend = OvbLegend.Build(classes, unchecked(seed * 7919 + draw));
            ImageResult result = await generate(Request(OvbPrompts.SemanticSegmentation(legend, style), image, seed + draw), cancel).ConfigureAwait(false);
            // The README resizes a mask back with NEAREST, so painted colours stay exact for the snap.
            ImageData painted = NearestTo(result, image.Width, image.Height);
            first ??= painted;
            firstLegend ??= legend;
            (byte[] labels, _) = OvbDecoder.SnapToLegend(painted.Rgb, painted.Width, painted.Height,
                legend.Select(e => (e.R, e.G, e.B)).ToArray());
            maps.Add(labels);
        }
        (byte[] voted, float[] agreement) = OvbDecoder.MajorityVote(maps, classes.Count);
        return new OvbSegmentation(classes, voted, agreement, image.Width, image.Height, first!, firstLegend!);
    }

    /// <summary>The region of <paramref name="image"/> that matches <paramref name="description"/>, as a 0/255 mask the size of the
    /// photo, run on <paramref name="spec"/>'s model.
    /// <para>Not reached from src: <c>VisionMode</c> has no referring mode, so the vision route does not call this. Planned
    /// use: a referring mode on the vision route, which would take the description from <c>VisionRequest.Prompt</c>. The
    /// decode it relies on (<c>ForegroundAgainst</c>) is pinned by the fixture's <c>refer_fg</c>, decoded from <c>refer_rgb</c>.</para></summary>
    public static async Task<(byte[] Mask, ImageData Painted)> ReferAsync(InferenceEngine engine, ModelSpec spec, ImageData image,
        string description, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        RequireHandled(spec);
        return await ReferAsync(Generator(engine, spec), image, description, Seed, cancel).ConfigureAwait(false);
    }

    /// <summary>The region of <paramref name="image"/> that matches <paramref name="description"/>, as a 0/255 mask the size of
    /// the photo (referring segmentation: the model paints the match red on black).</summary>
    public static async Task<(byte[] Mask, ImageData Painted)> ReferAsync(Func<ImageRequest, CancellationToken, Task<ImageResult>> generate,
        ImageData image, string description, int seed, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(generate);
        ArgumentNullException.ThrowIfNull(image);
        ImageResult result = await generate(Request(OvbPrompts.ReferringSegmentation(description), image, seed), cancel).ConfigureAwait(false);
        ImageData painted = NearestTo(result, image.Width, image.Height);
        // The release's rgb_to_foreground: nearer to the paint colour than to black, strictly (it has no further threshold).
        byte[] foreground = OvbDecoder.ForegroundAgainst(painted.Rgb, painted.Width, painted.Height, OvbPrompts.ReferringColor);
        byte[] mask = new byte[foreground.Length];
        for (int i = 0; i < mask.Length; i++) mask[i] = foreground[i] != 0 ? (byte)255 : (byte)0;
        return (mask, painted);
    }

    /// <summary>Every instance of <paramref name="phrase"/> in <paramref name="image"/>, run on <paramref name="spec"/>'s model.</summary>
    public static async Task<OvbInstanceSegmentation> InstancesAsync(InferenceEngine engine, ModelSpec spec, ImageData image, string phrase,
        CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        RequireHandled(spec);
        return await InstancesAsync(Generator(engine, spec), image, phrase, Seed, cancel).ConfigureAwait(false);
    }

    /// <summary>Instance segmentation through any picture source: the release's default prompt (<c>fixeddraw_32_lr</c>, first
    /// caption template), one generation, then <see cref="OvbInstances.Run"/> with the release's settings. <paramref name="seed"/>
    /// seeds both the generation and GrabCut's draws; the release derives the GrabCut seed from dataset ids a photo lacks.</summary>
    public static async Task<OvbInstanceSegmentation> InstancesAsync(Func<ImageRequest, CancellationToken, Task<ImageResult>> generate,
        ImageData image, string phrase, int seed, CancellationToken cancel, OvbInstanceSettings? settings = null)
    {
        ArgumentNullException.ThrowIfNull(generate);
        ArgumentNullException.ThrowIfNull(image);
        string prompt = OvbPrompts.InstanceSegmentation(phrase);
        ImageResult result = await generate(Request(prompt, image, seed), cancel).ConfigureAwait(false);
        cancel.ThrowIfCancellationRequested();
        (byte R, byte G, byte B)[] colors = OvbPrompts.InstanceColors.Select(e => (e.R, e.G, e.B)).ToArray();
        List<byte[]> masks = OvbInstances.Run(result.Rgb, result.Width, result.Height, image.Rgb, image.Width, image.Height, colors, seed, settings);
        return new OvbInstanceSegmentation(phrase, masks, image.Width, image.Height, NearestTo(result, image.Width, image.Height));
    }

    /// <summary>The instances as a <see cref="VisionResult"/>: one 0/255 mask per instance and, index-aligned, one detection per
    /// instance whose label is the phrase, score 1 (the release scores every instance 1) and box the mask's bounds.</summary>
    public static VisionResult ToVisionResult(OvbInstanceSegmentation instances)
    {
        ArgumentNullException.ThrowIfNull(instances);
        List<ImageData> masks = new(instances.Masks.Count);
        List<Detection> detections = new(instances.Masks.Count);
        foreach (byte[] mask in instances.Masks)
        {
            byte[] gray = new byte[mask.Length];
            int top = int.MaxValue, left = int.MaxValue, bottom = -1, right = -1;
            for (int i = 0; i < mask.Length; i++)
            {
                if (mask[i] == 0)
                    continue;
                gray[i] = 255;
                int y = i / instances.Width, x = i - y * instances.Width;
                top = Math.Min(top, y);
                bottom = Math.Max(bottom, y);
                left = Math.Min(left, x);
                right = Math.Max(right, x);
            }
            masks.Add(VisionMasks.ToImageData(gray, instances.Width, instances.Height));
            detections.Add(new Detection
            {
                Label = instances.Phrase,
                Score = 1.0,
                X = bottom < 0 ? 0 : left,
                Y = bottom < 0 ? 0 : top,
                Width = bottom < 0 ? 0 : right - left + 1,
                Height = bottom < 0 ? 0 : bottom - top + 1,
            });
        }
        return new VisionResult { Masks = masks, Detections = detections, Image = instances.Painted };
    }

    /// <summary>Relative inverse depth of <paramref name="image"/>.</summary>
    public static async Task<OvbDepth> DepthAsync(InferenceEngine engine, ModelSpec spec, ImageData image, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        RequireHandled(spec);
        return await DepthAsync(Generator(engine, spec), image, Seed, cancel).ConfigureAwait(false);
    }

    /// <summary>Depth through any picture source.</summary>
    public static async Task<OvbDepth> DepthAsync(Func<ImageRequest, CancellationToken, Task<ImageResult>> generate, ImageData image,
        int seed, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(generate);
        ArgumentNullException.ThrowIfNull(image);
        ImageResult result = await generate(Request(OvbPrompts.Depth, image, seed), cancel).ConfigureAwait(false);
        // The README resizes depth and normals back with BILINEAR.
        ImageData painted = BilinearTo(result, image.Width, image.Height);
        return new OvbDepth(OvbDecoder.DepthFromRgb(painted.Rgb, painted.Width, painted.Height), painted.Width, painted.Height, painted);
    }

    /// <summary>Camera-space surface normals of <paramref name="image"/>.</summary>
    public static async Task<OvbNormals> NormalsAsync(InferenceEngine engine, ModelSpec spec, ImageData image, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        RequireHandled(spec);
        return await NormalsAsync(Generator(engine, spec), image, Seed, cancel).ConfigureAwait(false);
    }

    /// <summary>Normals through any picture source.</summary>
    public static async Task<OvbNormals> NormalsAsync(Func<ImageRequest, CancellationToken, Task<ImageResult>> generate, ImageData image,
        int seed, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(generate);
        ArgumentNullException.ThrowIfNull(image);
        ImageResult result = await generate(Request(OvbPrompts.Normals, image, seed), cancel).ConfigureAwait(false);
        ImageData painted = BilinearTo(result, image.Width, image.Height);
        (float[] normals, bool[] valid) = OvbDecoder.NormalsFromRgb(painted.Rgb, painted.Width, painted.Height);
        return new OvbNormals(normals, valid, painted.Width, painted.Height, painted);
    }

    /// <summary>The segmentation as a <see cref="VisionResult"/>: one 0/255 mask per class in class order, and the painted picture.</summary>
    public static VisionResult ToVisionResult(OvbSegmentation segmentation)
    {
        ArgumentNullException.ThrowIfNull(segmentation);
        List<ImageData> masks = new(segmentation.Classes.Count);
        for (int c = 0; c < segmentation.Classes.Count; c++)
        {
            byte[] mask = new byte[segmentation.Labels.Length];
            for (int i = 0; i < mask.Length; i++)
                mask[i] = segmentation.Labels[i] == c ? (byte)255 : (byte)0;
            masks.Add(VisionMasks.ToImageData(mask, segmentation.Width, segmentation.Height));
        }
        return new VisionResult { Masks = masks, Image = segmentation.Painted };
    }

    /// <summary>The depth as a <see cref="VisionResult"/>: relative inverse depth, closer larger, one H×W plane.</summary>
    public static VisionResult ToVisionResult(OvbDepth depth)
    {
        ArgumentNullException.ThrowIfNull(depth);
        return new VisionResult
        {
            DepthMap = new VisionDepthMap
            {
                Values = new VisionArray(depth.InverseDepth, depth.Height, depth.Width),
                Kind = VisionDepthKind.RelativeInverse,
            },
            Image = depth.Painted,
        };
    }

    /// <summary>The normals as a <see cref="VisionResult"/>: camera-space unit normals H×W×3 and the painted picture.</summary>
    public static VisionResult ToVisionResult(OvbNormals normals)
    {
        ArgumentNullException.ThrowIfNull(normals);
        return new VisionResult
        {
            Normals = new VisionArray(normals.Normals, normals.Height, normals.Width, 3),
            Image = normals.Painted,
        };
    }

    /// <summary>The output grid used by the edit pipeline for both admission and the forward pass.</summary>
    internal static (int Width, int Height) GenerationSize(int width, int height)
    {
        (int w, int h) = Flux2EditRecipePipeline.ReferenceSize(width, height);
        if (w < 16 || h < 16)
            throw new ArgumentException($"Open Vision Banana requires at least 16 pixels per side after scaling the {width}x{height} reference.");
        return (w, h);
    }

    /// <summary>The image request for one task: the task prompt verbatim, the photo as the reference, the model's own sampling.</summary>
    public static ImageRequest Request(string prompt, ImageData image, int seed)
    {
        ArgumentNullException.ThrowIfNull(image);
        (int width, int height) = GenerationSize(image.Width, image.Height);
        return new ImageRequest
        {
            Prompt = prompt,
            Seed = seed,
            Width = width,
            Height = height,
            Img2Img = new Img2Img { InitImage = image, Mode = Img2ImgMode.Reference },
        };
    }

    /// <summary>Route each generation through image admission, including a vision caller's limits.</summary>
    internal static Func<ImageRequest, CancellationToken, Task<ImageResult>> Generator(InferenceEngine engine, ModelSpec spec,
        VisionRequest? controls = null)
    {
        ModelSpec image = ImageSpecFor(spec);
        return (request, cancel) => engine.Images.GenerateAsync(image, controls is null
            ? request : request with { Memory = controls.Memory, Vram = controls.Vram }, null, cancel);
    }

    private static void RequireHandled(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        if (!Handles(spec))
            throw new ArgumentException($"'{spec.Requested}' is not an Open Vision Banana model.", nameof(spec));
    }

    /// <summary>The generated picture at <paramref name="width"/>×<paramref name="height"/> by nearest neighbour.</summary>
    internal static ImageData NearestTo(ImageResult picture, int width, int height)
    {
        if (picture.Width == width && picture.Height == height)
            return new ImageData { Rgb = picture.Rgb, Width = width, Height = height };
        byte[] resized = OvbDecoder.NearestResize(picture.Rgb, picture.Width, picture.Height, width, height);
        return new ImageData { Rgb = resized, Width = width, Height = height };
    }

    /// <summary>The generated picture at <paramref name="width"/>×<paramref name="height"/> by bilinear interpolation.</summary>
    internal static ImageData BilinearTo(ImageResult picture, int width, int height)
    {
        if (picture.Width == width && picture.Height == height)
            return new ImageData { Rgb = picture.Rgb, Width = width, Height = height };
        // PIL BILINEAR semantics (antialiased when shrinking, each pass quantised to 8 bits), as the README's resize.
        float[] wide = new float[(long)width * height * 3];
        Resample.BilinearHwc8(picture.Rgb, picture.Width, picture.Height, 3, wide, width, height, antialias: true, quantizeU8: true);
        byte[] resized = new byte[wide.Length];
        for (int i = 0; i < resized.Length; i++)
            resized[i] = (byte)Math.Clamp((int)MathF.Round(wide[i]), 0, 255);
        return new ImageData { Rgb = resized, Width = width, Height = height };
    }
}
