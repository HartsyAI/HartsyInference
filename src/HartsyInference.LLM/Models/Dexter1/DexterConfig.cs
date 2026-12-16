using System.Text.Json;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The settings of a Dexter-1 checkpoint (<c>pretrained_model/config.json</c>) that the prefix layout, the heads and the step decoder
/// read. The layout switches the model was trained with are pinned to those values: another one would run without error and give wrong
/// actions. A numeric setting is taken at whatever value is in range. A key that is absent, or null, takes upstream's default where it has one;
/// a value of the wrong type or outside its range is refused. Settings only the frame and prompt preparation read (the crop and frame sizes, the
/// frame stride, the click hold, the token limit) are not read here: the code that uses them reads them.</summary>
public sealed record DexterConfig
{
    /// <summary>Values per cursor-state and action row: x, y, left, right, scroll.</summary>
    public const int ActionDim = 5;

    /// <summary>Rows a double click needs inside a step: two presses with a release between.</summary>
    public const int MinChunkSize = 4;

    /// <summary>Control rows each step covers.</summary>
    public required int ChunkSize { get; init; }

    /// <summary>Cursor-state rows in the prefix.</summary>
    public required int HistoryRows { get; init; }

    /// <summary>Row offset of the time markers inside the history.</summary>
    public required int ActionOffset { get; init; }

    /// <summary>Width of the pointer head's attention space.</summary>
    public required int PointerHiddenSize { get; init; }

    /// <summary>Learned tokens the status head reads.</summary>
    public required int StatusTokenCount { get; init; }

    /// <summary>Learned tokens shared by the pointer head and the step expert, or null for one token each.</summary>
    public int? SharedActionTokenCount { get; init; }

    /// <summary>Pixel at the centre of the coordinate encoding (x).</summary>
    public required float PixelMeanX { get; init; }

    /// <summary>Pixel at the centre of the coordinate encoding (y).</summary>
    public required float PixelMeanY { get; init; }

    /// <summary>Pixels per unit of the coordinate encoding.</summary>
    public required float PixelScalePx { get; init; }

    /// <summary>The head-token layout these settings give.</summary>
    public DexterHeadTokens HeadTokens => DexterHeadTokens.Create(StatusTokenCount, SharedActionTokenCount);

    /// <summary>Reads and checks <paramref name="json"/>, the text of <c>pretrained_model/config.json</c>.</summary>
    /// <exception cref="InvalidDataException">A setting is of the wrong type, out of range, or not one this code supports.</exception>
    public static DexterConfig FromJson(string json)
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
        PinText(root, "action_expert", "step");
        PinText(root, "vlm_backbone", "qwen3_5");
        PinText(root, "coordinate_space", "pixels");
        PinInt(root, "prefix_layout", 2);
        PinInt(root, "history_stride", 1);
        PinInt(root, "action_dim", ActionDim);
        PinFlag(root, "history_pos_embed", true, true);
        PinFlag(root, "include_instruction_age", false, false);
        PinFlag(root, "add_image_special_tokens", false, false);
        PinFlag(root, "pointer_global_first", true, false);
        PinFlag(root, "enable_task_status_head", true, false);
        PinFlag(root, "enable_pointer_head", true, false);
        PinFlag(root, "enable_intent_token", true, false);
        PinNull(root, "max_lm_image_tokens");
        PinNull(root, "resize_imgs_with_padding");
        PinInt(root, "num_vlm_layers", -1);
        float[] mean = Floats(root, "pixel_mean_xy", 2);
        float scale = Float(root, "pixel_scale_px");
        if (!(scale > 0f) || !float.IsFinite(scale) || !float.IsFinite(mean[0]) || !float.IsFinite(mean[1]))
        {
            throw new InvalidDataException("pixel_mean_xy must be finite and pixel_scale_px finite and positive.");
        }
        int? shared = OptionalInt(root, "shared_action_token_count", 1);
        return new DexterConfig
        {
            ChunkSize = Int(root, "chunk_size", null, MinChunkSize), HistoryRows = Int(root, "n_history_cursor_states", 1, 1),
            ActionOffset = Int(root, "action_offset", null, 1), PointerHiddenSize = Int(root, "pointer_head_hidden_size", 64, 1),
            StatusTokenCount = Int(root, "status_token_count", 1, 1), SharedActionTokenCount = shared,
            PixelMeanX = mean[0], PixelMeanY = mean[1], PixelScalePx = scale,
        };
    }

    /// <summary>The value of <paramref name="name"/>, or null when it is absent or null.</summary>
    private static JsonElement? Present(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        return value;
    }

    /// <summary>Whether a JSON number is written as an integer: <c>50.0</c> and <c>5e1</c> are not.</summary>
    private static bool IsWhole(JsonElement number) => number.GetRawText().AsSpan().IndexOfAny('.', 'e', 'E') < 0;

    private static int Int(JsonElement root, string name, int? fallback, int minimum)
    {
        int? value = OptionalInt(root, name, minimum) ?? fallback;
        return value ?? throw new InvalidDataException($"The Dexter config has no integer '{name}'.");
    }

    private static int? OptionalInt(JsonElement root, string name, int minimum)
    {
        if (Present(root, name) is not { } value)
        {
            return null;
        }
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number) || !IsWhole(value))
        {
            throw new InvalidDataException($"The Dexter config's '{name}' must be a whole number, got {value.GetRawText()}.");
        }
        if (number < minimum)
        {
            throw new InvalidDataException($"The Dexter config's '{name}' must be at least {minimum}, got {number}.");
        }
        return number;
    }

    private static float Float(JsonElement root, string name)
    {
        if (Present(root, name) is { ValueKind: JsonValueKind.Number } value && Math.Abs(value.GetDouble()) <= float.MaxValue)
        {
            return (float)value.GetDouble();
        }
        throw new InvalidDataException($"The Dexter config has no number '{name}' of float range.");
    }

    private static float[] Floats(JsonElement root, string name, int count)
    {
        if (Present(root, name) is not { ValueKind: JsonValueKind.Array } list || list.GetArrayLength() != count)
        {
            throw new InvalidDataException($"The Dexter config has no list '{name}' of {count} numbers.");
        }
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            if (list[i].ValueKind != JsonValueKind.Number || Math.Abs(list[i].GetDouble()) > float.MaxValue)
            {
                throw new InvalidDataException($"The Dexter config's '{name}' holds {list[i].GetRawText()}, not a number.");
            }
            result[i] = (float)list[i].GetDouble();
        }
        return result;
    }

    private static void PinText(JsonElement root, string name, string expected)
    {
        if (Present(root, name) is { } value && !(value.ValueKind == JsonValueKind.String && value.GetString() == expected))
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only '{expected}' is supported.");
        }
    }

    private static void PinInt(JsonElement root, string name, int expected)
    {
        if (Present(root, name) is { } value
            && !(value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int number) && number == expected && IsWhole(value)))
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only {expected} is supported.");
        }
    }

    private static void PinNull(JsonElement root, string name)
    {
        if (Present(root, name) is { } value)
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only null is supported.");
        }
    }

    private static void PinFlag(JsonElement root, string name, bool expected, bool whenMissing)
    {
        bool actual = whenMissing;
        if (Present(root, name) is { } value)
        {
            if (value.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
            {
                throw new InvalidDataException($"The Dexter config's {name} must be true or false, got {value.GetRawText()}.");
            }
            actual = value.ValueKind == JsonValueKind.True;
        }
        if (actual != expected)
        {
            throw new InvalidDataException(
                $"The Dexter config sets {name} to {(actual ? "true" : "false")}; only {(expected ? "true" : "false")} is supported.");
        }
    }
}
