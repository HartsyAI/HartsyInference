using System.Text.Json;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The settings of a Dexter-1 checkpoint that only the image preparation reads: the pixel budget of the frame and the size of the
/// zoomed crop and of its rendering.</summary>
public sealed record DexterVisionSettings
{
    /// <summary>Upstream's pixel limit for a frame when the checkpoint names none (a 1920 x 1080 screen).</summary>
    public const int DefaultMaxImagePixels = 1920 * 1080;

    /// <summary>The most pixels a frame keeps after it is resized.</summary>
    public required int MaxImagePixels { get; init; }

    /// <summary>Side of the square cut out of the frame around the cursor, in frame pixels.</summary>
    public required int FoveaCropPixels { get; init; }

    /// <summary>Side the crop is rendered at for the tower, a multiple of the tower's patch block.</summary>
    public required int FoveaRenderPixels { get; init; }

    /// <summary>Reads and checks <paramref name="json"/>, the text of <c>pretrained_model/config.json</c>.</summary>
    /// <exception cref="InvalidDataException">A setting is missing, of the wrong type, or not positive.</exception>
    public static DexterVisionSettings FromJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        JsonElement root;
        try
        {
            using JsonDocument document = JsonDocument.Parse(json);
            root = document.RootElement.Clone();
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException("The Dexter config is not valid JSON.", ex);
        }
        if (root.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException("A Dexter config is a JSON object.");
        }
        return new DexterVisionSettings
        {
            MaxImagePixels = Positive(root, "max_image_pixels") ?? DefaultMaxImagePixels,
            FoveaCropPixels = Positive(root, "fovea_crop_px") ?? throw new InvalidDataException("The Dexter config has no 'fovea_crop_px'."),
            FoveaRenderPixels = Positive(root, "fovea_render_px") ?? throw new InvalidDataException("The Dexter config has no 'fovea_render_px'."),
        };
    }

    private static int? Positive(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number)
            || value.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') >= 0)
        {
            throw new InvalidDataException($"The Dexter config's '{name}' must be a whole number, got {value.GetRawText()}.");
        }
        if (number < 1)
        {
            throw new InvalidDataException($"The Dexter config's '{name}' must be at least 1, got {number}.");
        }
        return number;
    }
}
