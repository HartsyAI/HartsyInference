using System.Collections;
using System.Globalization;
using System.Text.Json;

namespace HartsyInference.Engine.Features;

/// <summary>Typed reads out of <c>ImageRequest.Extra</c> for the knobs the flat contract does not name. The contract is frozen, so features whose resolvers need extra parameters (ControlNet union type, IP-Adapter model/weight/window, Redux blending) source them here under documented keys and fall back to sensible defaults when absent. <para>Keys: <c>controlnet.union_type.{index}</c> (string, per-slot union control type, e.g. "canny"); <c>ipadapter.model</c> (string, adapter id/path — absent disables IP-Adapter); <c>ipadapter.clipvision</c> (string, CLIP-Vision override); <c>ipadapter.weight</c> (number, default 1.0); <c>ipadapter.start</c> (number, default 0.0); <c>ipadapter.end</c> (number, default 1.0); <c>ipadapter.weight_type</c> (string, default "standard"); <c>redux.stylemodel</c> (string, projector id/path — absent disables Redux); <c>redux.multiply</c> (number, default 1.0); <c>redux.merge</c> (number 0..1, default 1.0); <c>redux.apply_start</c> (number, default 0.0); <c>flux.tools_control_image</c> (<see cref="Requests.ImageData"/>, FLUX.1 Canny/Depth's already-preprocessed control hint — absent means the checkpoint is driven as vanilla Flux or FLUX.1 Fill instead); <c>slg.uncond_skip_layers</c>, <c>slg.layers</c> (integer lists, see <see cref="IntList"/>), <c>slg.scale</c>, <c>slg.start</c>, <c>slg.stop</c> (numbers) for skip-layer guidance, each defaulting to the family's own recipe.</para></summary>
public static class RequestExtras
{
    /// <summary>Per-slot ControlNet union control type key, e.g. <c>controlnet.union_type.0</c>.</summary>
    public const string ControlNetUnionTypePrefix = "controlnet.union_type.";

    /// <summary>IP-Adapter model id or path; absent/blank means the feature stays off even when prompt images are set.</summary>
    public const string IpAdapterModel = "ipadapter.model";

    /// <summary>CLIP-Vision model override for the IP-Adapter image encoder.</summary>
    public const string IpAdapterClipVision = "ipadapter.clipvision";

    /// <summary>IP-Adapter conditioning weight.</summary>
    public const string IpAdapterWeight = "ipadapter.weight";

    /// <summary>Fraction of the schedule at which IP-Adapter conditioning starts.</summary>
    public const string IpAdapterStart = "ipadapter.start";

    /// <summary>Fraction of the schedule at which IP-Adapter conditioning ends.</summary>
    public const string IpAdapterEnd = "ipadapter.end";

    /// <summary>IP-Adapter per-layer weight ramp name.</summary>
    public const string IpAdapterWeightType = "ipadapter.weight_type";

    /// <summary>Redux style-model (projector) id or path; absent/blank means Redux stays off.</summary>
    public const string ReduxStyleModel = "redux.stylemodel";

    /// <summary>Redux embedding multiplier.</summary>
    public const string ReduxMultiply = "redux.multiply";

    /// <summary>Redux merge strength 0..1 (ConditioningAverage weight; reduces to a scalar on the redux tokens).</summary>
    public const string ReduxMerge = "redux.merge";

    /// <summary>Fraction of the schedule at which Redux conditioning starts applying.</summary>
    public const string ReduxApplyStart = "redux.apply_start";

    /// <summary>FLUX.1 Canny/Depth's already-preprocessed control hint (<see cref="Requests.ImageData"/>) — the host runs the edge/depth annotator (it needs host-app image types) and hands back the finished map. Absent means no Tools control image was supplied; the recipe still resolves the checkpoint's actual variant from the loaded weights, so an absent hint on a genuine Tools checkpoint surfaces as <see cref="Diffusion.Pipelines.FluxPipeline"/>'s own clear "requires a control image" error rather than a silent fallback.</summary>
    public const string FluxToolsControlImage = "flux.tools_control_image";

    /// <summary>Blocks (0-indexed) the unconditional branch skips — "two-pass" skip-layer guidance. An empty list turns it
    /// off; absent keeps the family's default.</summary>
    public const string SlgUncondSkipLayers = "slg.uncond_skip_layers";

    /// <summary>Blocks (0-indexed) an extra conditional branch skips in "three-pass" skip-layer guidance, which adds
    /// <c>scale·(cond − skipped)</c>. Empty or a zero <see cref="SlgScale"/> runs no extra branch.</summary>
    public const string SlgLayers = "slg.layers";

    /// <summary>Qwen-Image-Layered: how many RGBA layers to decompose the input image into (number, default 4, at least 1).</summary>
    public const string LayeredLayers = "layered.layers";

    /// <summary>Qwen-Image-Layered: the resolution bucket, 640 or 1024 (number, default 640), that sets the working size from the input image's aspect ratio.</summary>
    public const string LayeredResolution = "layered.resolution";

    /// <summary>Qwen-Image-Layered: diffusers' <c>cfg_normalize</c> (boolean, default false; not implemented, so true is refused).</summary>
    public const string LayeredCfgNormalize = "layered.cfg_normalize";

    /// <summary>Weight of the three-pass skip-layer guidance term.</summary>
    public const string SlgScale = "slg.scale";

    /// <summary>Fraction of the steps at which skip-layer guidance starts.</summary>
    public const string SlgStart = "slg.start";

    /// <summary>Fraction of the steps at which skip-layer guidance stops (exclusive).</summary>
    public const string SlgStop = "slg.stop";

    /// <summary>Edit references attend through cached keys and values (true, ai-toolkit's <c>kv_cache</c> default) or ride
    /// in the live sequence (false, for an adapter trained with <c>kv_cache: false</c>).</summary>
    public const string ReferenceKvCache = "reference.kv_cache";

    /// <summary>Pixel budget of each reference's VAE copy (scaled down only); 0 keeps each image's own size.</summary>
    public const string ReferenceMaxPixels = "reference.max_pixels";

    /// <summary>Pixel budget of each reference's copy for the text encoder's vision tower (scaled down only).</summary>
    public const string ReferenceVisionPixels = "reference.vision_pixels";

    /// <summary>The folder of a prompt upsampler to rewrite the prompt with first, or <c>default</c> for the family's own under the models
    /// root. Absent sends the prompt as typed. FLUX.3 only (see <see cref="Flux3PromptUpsampler"/>).</summary>
    public const string PromptUpsampler = "prompt.upsampler";

    /// <summary>The precision the upsampler's projections load at: <c>native</c>, <c>q8_0</c>, <c>q6_k</c>, <c>q5_k</c> or <c>q4_k</c>. Absent
    /// picks the widest that fits.</summary>
    public const string PromptUpsamplerPrecision = "prompt.upsampler_precision";

    /// <summary>The edit layout a reference-trained adapter expects: <c>ostris</c> (default, ai-toolkit's edit LoRAs, kv cache
    /// or joint) or <c>colorize</c> (one page between the image and the text, <c>sorryhyun/moss-image-colorize</c>).</summary>
    public const string ReferenceLayout = "reference.layout";

    /// <summary>The colorize layout's reference scale: the page's VAE copy is the target divided by this per side (default 2).</summary>
    public const string ReferenceScale = "reference.ref_scale";

    /// <summary>The reference adapter a reference request uses: a catalog name or a file name in the LoRA folders. Empty or absent
    /// means the released adapter.</summary>
    public const string ReferenceAdapter = "reference.adapter";

    /// <summary>The adapter's strength, the gate's scale on its LoRA. The reference's tokens still join at 0; only the LoRA drops out. To
    /// leave the reference out, send no reference images.</summary>
    public const string ReferenceStrength = "reference.strength";

    /// <summary>The reference guidance scale (the adapter's <c>ref_guidance</c>): 1 costs no extra call.</summary>
    public const string ReferenceGuidance = "reference.guidance";

    /// <summary>The correction after the reference combine: <c>apg</c>, <c>rescale</c> or <c>none</c>.</summary>
    public const string ReferenceCorrection = "reference.correction";

    /// <summary>The blend for the rescale correction, in [0, 1].</summary>
    public const string ReferenceRescalePhi = "reference.rescale_phi";

    /// <summary>The first denoising fraction with extra reference guidance.</summary>
    public const string ReferenceStart = "reference.start";

    /// <summary>The last denoising fraction with extra reference guidance.</summary>
    public const string ReferenceEnd = "reference.end";

    /// <summary>What steps outside the window do: <c>keep</c> (the reference stays in both branches) or <c>drop</c> (plain CFG on the base).</summary>
    public const string ReferenceOutside = "reference.outside";

    /// <summary>Restore the pixels an edit did not change from the image it edited (boolean, default true). Ideogram 4.6 only, and only when the
    /// output has that image's size. Turn it off for an edit that changes the whole image slightly, which it can partly revert.</summary>
    public const string EditSnapback = "edit.snapback";

    /// <summary>Expand the prompt into a JSON caption first (a folder: Ideogram's <c>magic_prompt_lora</c>, as its 4.6 repositories ship it).
    /// Absent or blank sends the prompt as written. Ideogram 4.6 only.</summary>
    public const string MagicPromptAdapter = "magic_prompt.adapter";

    /// <summary>The Iris-Z task: <c>image</c> (prompt to image), <c>rgbd</c> (prompt to image and depth), <c>depth</c> (the init
    /// image to its depth map) or <c>paint</c> (the init image is a depth map to generate from). Absent means <c>depth</c> when an
    /// init image is set and <c>image</c> otherwise.</summary>
    public const string IrisZTask = "irisz.task";

    /// <summary>How an Iris-Z <c>depth</c> result is rendered into the image: <c>colours</c> (default; near red, far blue,
    /// sky black), <c>depth</c> (grey, bright is far) or <c>disparity</c> (grey, bright is near). The log depth itself is
    /// always returned in <see cref="Requests.ImageResult.Depth"/>.</summary>
    public const string IrisZDepthFormat = "irisz.depth_format";

    /// <summary>How an Iris-Z <c>paint</c> init image encodes depth: <c>depth</c> (default, bright is far) or <c>disparity</c>
    /// (bright is near).</summary>
    public const string IrisZInputDepthFormat = "irisz.input_depth_format";

    /// <summary>The working size of the Iris-Z <c>depth</c> and <c>paint</c> tasks, 512 or 1024 (about that many pixels
    /// squared). Absent means 1024 for <c>paint</c>, and for <c>depth</c> 512 below 0.5 megapixels and 1024 above.</summary>
    public const string IrisZResolution = "irisz.resolution";

    /// <summary>Sampling steps of the Iris-Z <c>depth</c> task (default 4); the request's step count applies to generation only.</summary>
    public const string IrisZDepthSteps = "irisz.depth_steps";

    /// <summary>How many seeds the Iris-Z <c>depth</c> task combines (default 1; the published benchmarks use 10).</summary>
    public const string IrisZDepthSeeds = "irisz.depth_seeds";

    /// <summary>Returns the jointly denoised depth of an Iris-Z <c>rgbd</c> run instead of estimating it again from the
    /// finished image (the default, which is sharper).</summary>
    public const string IrisZJointDepth = "irisz.joint_depth";

    /// <summary>The boolean at <paramref name="key"/> (<c>true/false</c>, <c>on/off</c>, <c>1/0</c>, or a JSON boolean), or
    /// <paramref name="fallback"/> when absent or unparseable (logged).</summary>
    public static bool Bool(IReadOnlyDictionary<string, object>? extra, string key, bool fallback)
    {
        if (extra is null || !extra.TryGetValue(key, out object? value) || value is null)
            return fallback;
        switch (value)
        {
            case bool flag:
                return flag;
            case JsonElement { ValueKind: JsonValueKind.True }:
                return true;
            case JsonElement { ValueKind: JsonValueKind.False }:
                return false;
        }
        string text = (value is JsonElement json ? json.ToString() : Convert.ToString(value, CultureInfo.InvariantCulture) ?? "").Trim();
        if (text is "1" || text.Equals("true", StringComparison.OrdinalIgnoreCase) || text.Equals("on", StringComparison.OrdinalIgnoreCase))
            return true;
        if (text is "0" || text.Equals("false", StringComparison.OrdinalIgnoreCase) || text.Equals("off", StringComparison.OrdinalIgnoreCase))
            return false;
        HartsyInference.Core.Logging.Logs.Warning($"[Features][Extra] '{key}' is not a boolean ('{value}'); using {fallback}.");
        return fallback;
    }

    /// <summary>The string at <paramref name="key"/>, or <paramref name="fallback"/> when absent or blank.</summary>
    public static string? String(IReadOnlyDictionary<string, object>? extra, string key, string? fallback = null)
    {
        if (extra is null || !extra.TryGetValue(key, out object? value) || value is null)
        {
            return fallback;
        }
        string? text = value as string ?? Convert.ToString(value, CultureInfo.InvariantCulture);
        return string.IsNullOrWhiteSpace(text) ? fallback : text;
    }

    /// <summary>The number at <paramref name="key"/>, or <paramref name="fallback"/> when absent or unparseable.</summary>
    public static double Number(IReadOnlyDictionary<string, object>? extra, string key, double fallback)
    {
        if (extra is null || !extra.TryGetValue(key, out object? value) || value is null)
        {
            return fallback;
        }
        try
        {
            // A request body deserializes extras as JsonElement, which Convert cannot read: take the number directly.
            double number = value switch
            {
                JsonElement { ValueKind: JsonValueKind.Number } json => json.GetDouble(),
                JsonElement { ValueKind: JsonValueKind.String } json => double.Parse(json.GetString() ?? "", CultureInfo.InvariantCulture),
                JsonElement json => throw new FormatException($"expected a number, got {json.ValueKind}"),
                _ => Convert.ToDouble(value, CultureInfo.InvariantCulture),
            };
            // double.Parse accepts "NaN" and "Infinity"; a non-finite extra is never a valid setting.
            if (!double.IsFinite(number))
            {
                throw new FormatException($"expected a finite number, got '{value}'");
            }
            return number;
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException)
        {
            HartsyInference.Core.Logging.Logs.Warning($"[Features][Extra] '{key}' is not a number ('{value}'); using {fallback}. {ex.Message}");
            return fallback;
        }
    }

    /// <summary>The integer list at <paramref name="key"/>: a comma- or space-separated string (<c>"22, 24"</c>; blank or
    /// <c>none</c> is the empty list), one number, or a sequence of numbers (including a JSON array). Null when absent, or unparseable
    /// (logged), so the caller's default applies.</summary>
    public static IReadOnlyList<int>? IntList(IReadOnlyDictionary<string, object>? extra, string key)
    {
        if (extra is null || !extra.TryGetValue(key, out object? value) || value is null)
        {
            return null;
        }
        try
        {
            return value switch
            {
                string text => ParseIntList(text),
                JsonElement { ValueKind: JsonValueKind.String } json => ParseIntList(json.GetString() ?? ""),
                JsonElement { ValueKind: JsonValueKind.Array } json => [.. json.EnumerateArray().Select(item => item.GetInt32())],
                JsonElement json => [json.GetInt32()],
                IEnumerable sequence => [.. sequence.Cast<object>().Select(item => Convert.ToInt32(item, CultureInfo.InvariantCulture))],
                _ => [Convert.ToInt32(value, CultureInfo.InvariantCulture)],
            };
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException or InvalidOperationException)
        {
            HartsyInference.Core.Logging.Logs.Warning($"[Features][Extra] '{key}' is not a list of integers ('{value}'); using the default. {ex.Message}");
            return null;
        }
    }

    private static int[] ParseIntList(string text) => string.Equals(text.Trim(), "none", StringComparison.OrdinalIgnoreCase)
        ? []
        : [.. text.Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(item => int.Parse(item, NumberStyles.Integer, CultureInfo.InvariantCulture))];

    /// <summary>The ControlNet union control type declared for slot <paramref name="index"/>, or null for none.</summary>
    public static string? ControlNetUnionType(IReadOnlyDictionary<string, object>? extra, int index) =>
        String(extra, ControlNetUnionTypePrefix + index.ToString(CultureInfo.InvariantCulture));

    /// <summary>The <see cref="Requests.ImageData"/> at <paramref name="key"/>, or null when absent or not actually an <see cref="Requests.ImageData"/> (the bag is <c>object</c>-valued; a host bug that puts the wrong type under this key should surface as "no image", not an <see cref="InvalidCastException"/> mid-generation).</summary>
    public static Requests.ImageData? Image(IReadOnlyDictionary<string, object>? extra, string key)
    {
        if (extra is null || !extra.TryGetValue(key, out object? value))
        {
            return null;
        }
        return value as Requests.ImageData;
    }
}
