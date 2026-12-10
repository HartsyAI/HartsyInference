// Transcribed and modified from Open Vision Banana @ d457d3f (Apache-2.0); see NOTICE in this folder.
using System.Globalization;
using System.Text;

namespace HartsyInference.Engine.Vision.OpenVisionBanana;

/// <summary>One class of a segmentation legend: the name the model reads and the colour it is asked to paint it.</summary>
public readonly record struct OvbLegendEntry(string Name, byte R, byte G, byte B);

/// <summary>How a semantic-segmentation prompt spells its colour mapping.</summary>
public enum OvbSemsegStyle
{
    /// <summary>The release README's prompt: <c>{"road": [8,4,249], ...}</c>, "leave everything else black".</summary>
    Quickstart,

    /// <summary>The benchmark prompt of the evaluation code (<c>make_selective_prompt</c>): <c>{ 'road': [8, 4, 249], ... }</c>,
    /// pixels outside the listed classes "must be black and must not be forced into a listed class".
    /// <para>Not reached from src: the vision route sends <see cref="Quickstart"/>. Planned use: a COCO run that matches the
    /// evaluation code's protocol, through the generator overload of <c>OvbPerception.SegmentAsync</c>, which takes a style (the
    /// engine overload does not). Pinned by the <c>selectivePrompt</c> entry of the parity fixture
    /// (<c>Fixtures/ovb_decoders/meta.json</c>).</para></summary>
    Selective,
}

/// <summary>The task prompts Open Vision Banana was trained on, verbatim from FunAILab/Open-Vision-Banana's README and the
/// OpenVisionBanana/OpenVisionBanana evaluation code @ d457d3f. The model reads them as typed: they go to the text encoder
/// without emphasis, tag or region parsing (see <see cref="Recipes.Image.Flux2EditRecipePipeline"/>).</summary>
public static class OvbPrompts
{
    /// <summary>Longest class or phrase accepted: the encoder reads 512 tokens in all, and a long name starves the legend.</summary>
    public const int MaxNameLength = 80;

    /// <summary>Relative inverse depth as neutral grayscale (closer is brighter), README prompt.</summary>
    public const string Depth =
        "Estimate a dense relative inverse-depth map for the input image. Produce exactly one output value "
        + "for every input pixel at the same pixel location, with closer points brighter and farther points "
        + "darker. Encode the result as neutral grayscale (R=G=B) using one consistent mapping over the "
        + "complete image. Preserve object silhouettes, thin structures, occlusion boundaries, smooth surfaces, "
        + "and small depth changes. Do not alter the scene or add texture, shading, color, text, labels, "
        + "legends, borders, or objects; return only the registered depth map.";

    /// <summary>Camera-space unit surface normals, <c>R=(1-x)/2, G=(1+y)/2, B=(1+z)/2</c>, README prompt.</summary>
    public const string Normals =
        "Create a dense camera-space unit surface-normal map registered to the input. Use +x image-right, "
        + "+y image-up, +z toward the camera and encode (x,y,z) as R=(1-x)/2, G=(1+y)/2, B=(1+z)/2. "
        + "Preserve planes, curved surfaces, thin structures, and sharp orientation boundaries; "
        + "return only the RGB normal map.";

    /// <summary>The colour the referring-segmentation prompt asks the matching region to be painted.</summary>
    public static readonly (byte R, byte G, byte B) ReferringColor = (220, 30, 30);

    /// <summary>The 32 colours of the release's default instance prompt (<c>fixeddraw_32_lr</c>): the named instance palette
    /// (<c>common/instanceseg/instance_palette_named.json</c>) in its farthest-point order (<c>named_separation_order</c>), the
    /// i-th instance in a left-to-right scan painted the i-th colour. The decoder snaps to these, in this order.</summary>
    public static readonly IReadOnlyList<OvbLegendEntry> InstanceColors =
    [
        new("blue", 30, 60, 220), new("lime", 170, 235, 40), new("red", 220, 30, 30), new("sky blue", 120, 200, 235),
        new("dark green", 20, 90, 35), new("pink", 250, 130, 190), new("apricot", 255, 180, 120), new("mint", 150, 240, 180),
        new("wine", 110, 30, 60), new("magenta", 230, 40, 200), new("navy", 20, 25, 110), new("green", 40, 160, 50),
        new("yellow", 250, 225, 30), new("brown", 130, 75, 40), new("white", 250, 250, 250), new("olive", 120, 120, 25),
        new("lavender", 200, 170, 235), new("teal", 20, 130, 130), new("orange", 245, 130, 30), new("hot pink", 255, 40, 150),
        new("plum", 150, 70, 140), new("gray", 140, 140, 140), new("purple", 140, 30, 170), new("beige", 235, 220, 170),
        new("steel blue", 70, 130, 180), new("cyan", 40, 210, 210), new("royal blue", 55, 90, 210), new("sea green", 45, 170, 120),
        new("rust", 180, 70, 25), new("mustard", 205, 170, 30), new("mauve", 200, 150, 170), new("maroon", 125, 25, 30),
    ];

    /// <summary>The caption templates of the instance prompt (<c>BASE_TEMPLATES</c>); <c>{np}</c> is the noun phrase. The release
    /// picks one per query by a hash of the dataset ids, which a single photo does not have.</summary>
    public static readonly IReadOnlyList<string> InstanceTemplates =
    [
        "[TASK: INSTANCE_SEGMENTATION] This image shows segmentation masks for {np} from the input image. The background is set to "
            + "black color [0, 0, 0]. Each {np} instance is represented by a solid mask, and a different color is used for each mask.",
        "[TASK: INSTANCE_SEGMENTATION] This image shows segmentation masks for {np} from the input image. The background is set to "
            + "black color [0, 0, 0]. Each {np} is represented by a different color.",
        "[TASK: INSTANCE_SEGMENTATION] Generate an instance segmentation visualization of this image. Each \"{np}\" is colored "
            + "differently. Leave everything else black [0, 0, 0].",
        "[TASK: INSTANCE_SEGMENTATION] This image is a segmentation task derived from the input. The \"{np}\" instances are each "
            + "represented by a unique, solid color on a black [0, 0, 0] background.",
    ];

    private const string LeftToRightNumbering =
        " Instances are numbered by where their mask first appears in a left-to-right scan of the image (ties broken top to bottom).";

    /// <summary>The instance-segmentation prompt for <paramref name="phrase"/> (one noun phrase): a caption template, the
    /// left-to-right numbering rule and the full 32-colour assignment list, as the release's <c>build_draw_prompt</c> writes it for
    /// <c>fixeddraw_32_lr</c>. <paramref name="template"/> picks the caption (0, the first and primary one, by default).</summary>
    public static string InstanceSegmentation(string phrase, int template = 0)
    {
        ValidateName(phrase, nameof(phrase), allowApostrophe: true);
        if ((uint)template >= (uint)InstanceTemplates.Count)
            throw new ArgumentOutOfRangeException(nameof(template), template, $"The instance prompt has {InstanceTemplates.Count} templates.");
        StringBuilder prompt = new(InstanceTemplates[template].Replace("{np}", phrase, StringComparison.Ordinal));
        prompt.Append(LeftToRightNumbering).Append(" The 1st ").Append(phrase).Append(" is ").Append(InstanceColors[0].Name);
        for (int i = 1; i < InstanceColors.Count; i++)
            prompt.Append(", the ").Append(Ordinal(i + 1)).Append(" is ").Append(InstanceColors[i].Name);
        return prompt.Append('.').ToString();
    }

    private static string Ordinal(int i)
    {
        string suffix = i % 100 is >= 10 and <= 13 ? "th" : (i % 10) switch { 1 => "st", 2 => "nd", 3 => "rd", _ => "th" };
        return i.ToString(CultureInfo.InvariantCulture) + suffix;
    }

    /// <summary>The semantic-segmentation prompt for <paramref name="legend"/>, classes in the order given.</summary>
    public static string SemanticSegmentation(IReadOnlyList<OvbLegendEntry> legend, OvbSemsegStyle style = OvbSemsegStyle.Quickstart)
    {
        ArgumentNullException.ThrowIfNull(legend);
        if (legend.Count == 0)
            throw new ArgumentException("A segmentation prompt needs at least one class.", nameof(legend));
        StringBuilder map = new();
        for (int i = 0; i < legend.Count; i++)
        {
            OvbLegendEntry entry = legend[i];
            ValidateName(entry.Name, nameof(legend), allowApostrophe: style == OvbSemsegStyle.Quickstart);
            if (i > 0)
                map.Append(", ");
            map.Append(style == OvbSemsegStyle.Quickstart ? '"' : '\'').Append(entry.Name).Append(style == OvbSemsegStyle.Quickstart ? '"' : '\'').Append(": ");
            string sep = style == OvbSemsegStyle.Quickstart ? "," : ", ";
            map.Append('[').Append(entry.R.ToString(CultureInfo.InvariantCulture)).Append(sep)
                .Append(entry.G.ToString(CultureInfo.InvariantCulture)).Append(sep)
                .Append(entry.B.ToString(CultureInfo.InvariantCulture)).Append(']');
        }
        return style == OvbSemsegStyle.Quickstart
            ? "[TASK: SEMANTIC_SEGMENTATION] Generate a semantic segmentation visualization of the input image, using this color mapping: {"
                + map + "} Color each pixel of a listed class with its color and leave everything else black. "
                + "Output only the segmentation visualization image."
            : "[TASK: SEMANTIC_SEGMENTATION] Generate a semantic segmentation visualization of the input image, "
                + "using this color mapping for the listed classes: { " + map + " }. "
                + "Paint pixels belonging to a listed class with exactly its RGB color. "
                + "Pixels that do not belong to one of these listed classes must be black [0, 0, 0] "
                + "and must not be forced into a listed class. Output only the segmentation visualization image.";
    }

    /// <summary>The referring-segmentation prompt: the region matching <paramref name="description"/> is painted
    /// <see cref="ReferringColor"/>, everything else black.</summary>
    public static string ReferringSegmentation(string description)
    {
        ValidateName(description, nameof(description), allowApostrophe: true);
        (byte r, byte g, byte b) = ReferringColor;
        return "[TASK: REFERRING_SEGMENTATION] Segment the region that best matches this description: \"" + description
            + "\". Paint the matching region red [" + r + ", " + g + ", " + b + "] and leave everything else black [0, 0, 0]. "
            + "Output only the segmentation mask image.";
    }

    /// <summary>Refuses a name that would break the prompt's own structure: it sits inside quotes inside a braced mapping. An
    /// apostrophe only breaks the single-quoted spelling, so the double-quoted ones allow it.</summary>
    internal static void ValidateName(string? name, string parameter, bool allowApostrophe = false)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("A class name or description cannot be empty.", parameter);
        if (name.Length > MaxNameLength)
            throw new ArgumentException($"'{name[..20]}...' is longer than {MaxNameLength} characters.", parameter);
        foreach (char c in name)
        {
            if (c is '"' or '\\' or '{' or '}' || (c == '\'' && !allowApostrophe) || char.IsControl(c))
                throw new ArgumentException($"'{name}' contains a character the prompt format cannot carry ({(char.IsControl(c) ? "a control character" : c.ToString())}).", parameter);
        }
    }
}
