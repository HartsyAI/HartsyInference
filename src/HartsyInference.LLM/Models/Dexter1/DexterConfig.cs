using System.Text.Json;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The shipped settings of a Dexter-1 checkpoint (<c>pretrained_model/config.json</c>). Only the values the checkpoint ships are
/// accepted: the model was trained with them, and a different one would run without error and give wrong actions.</summary>
public sealed record DexterConfig
{
    /// <summary>Default of <c>max_image_pixels</c> upstream when the file has none.</summary>
    public const int DefaultMaxImagePixels = 1920 * 1080;

    /// <summary>Values per cursor-state and action row: x, y, left, right, scroll.</summary>
    public const int ActionDim = 5;

    /// <summary>Frames the vision tower reads as one temporal patch.</summary>
    public const int InputFrames = 2;

    /// <summary>Control rows each step covers.</summary>
    public required int ChunkSize { get; init; }

    /// <summary>Cursor-state rows in the prefix.</summary>
    public required int HistoryRows { get; init; }

    /// <summary>Row offset of the time markers inside the history.</summary>
    public required int ActionOffset { get; init; }

    /// <summary>Control rows per second.</summary>
    public required int ControlHz { get; init; }

    /// <summary>How long a press is held, in milliseconds.</summary>
    public required int ClickHoldMs { get; init; }

    /// <summary>Distance between the two input frames, in milliseconds.</summary>
    public required int InputFrameStrideMs { get; init; }

    /// <summary>Side of the crop around the cursor, in source pixels.</summary>
    public required int FoveaCropPx { get; init; }

    /// <summary>Side the crop is rendered at.</summary>
    public required int FoveaRenderPx { get; init; }

    /// <summary>Pixel budget of the frame.</summary>
    public required int MaxImagePixels { get; init; }

    /// <summary>Width of the pointer head's attention space.</summary>
    public required int PointerHiddenSize { get; init; }

    /// <summary>Learned tokens the status head reads.</summary>
    public required int StatusTokenCount { get; init; }

    /// <summary>Learned tokens shared by the pointer head and the step expert, or null for one token each.</summary>
    public int? SharedActionTokenCount { get; init; }

    /// <summary>Longest prompt, in tokens.</summary>
    public required int TokenizerMaxLength { get; init; }

    /// <summary>Pixel at the centre of the coordinate encoding (x).</summary>
    public required float PixelMeanX { get; init; }

    /// <summary>Pixel at the centre of the coordinate encoding (y).</summary>
    public required float PixelMeanY { get; init; }

    /// <summary>Pixels per unit of the coordinate encoding.</summary>
    public required float PixelScalePx { get; init; }

    /// <summary>The head-token layout these settings give.</summary>
    public DexterHeadTokens HeadTokens => DexterHeadTokens.Create(StatusTokenCount, SharedActionTokenCount);

    /// <summary>Reads and checks <paramref name="json"/>, the text of <c>pretrained_model/config.json</c>.</summary>
    public static DexterConfig FromJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException("A Dexter config is a JSON object.");
        }
        Pin(root, "action_expert", "step");
        Pin(root, "vlm_backbone", "qwen3_5");
        Pin(root, "coordinate_space", "pixels");
        Pin(root, "prefix_layout", 2);
        Pin(root, "history_stride", 1);
        Pin(root, "action_dim", ActionDim);
        PinFlag(root, "history_pos_embed", true, true);
        PinFlag(root, "include_instruction_age", false, false);
        PinFlag(root, "pointer_global_first", true, false);
        PinFlag(root, "enable_task_status_head", true, false);
        PinFlag(root, "enable_pointer_head", true, false);
        PinFlag(root, "enable_intent_token", true, false);
        PinNull(root, "max_lm_image_tokens");
        PinNull(root, "resize_imgs_with_padding");
        PinNull(root, "num_vlm_layers", -1);
        if (root.TryGetProperty("add_image_special_tokens", out JsonElement special) && special.ValueKind == JsonValueKind.True)
        {
            throw new InvalidDataException("add_image_special_tokens is not supported.");
        }
        int chunk = Int(root, "chunk_size"), offset = Int(root, "action_offset"), hz = Int(root, "control_hz");
        if (chunk < 4)
        {
            throw new InvalidDataException($"A step plays a double click on 4 rows; chunk_size {chunk} is too small.");
        }
        if (offset < 1)
        {
            throw new InvalidDataException("action_offset must be at least 1.");
        }
        if (hz < 1)
        {
            throw new InvalidDataException("control_hz must be at least 1.");
        }
        int crop = Int(root, "fovea_crop_px"), render = Int(root, "fovea_render_px");
        if (crop < 1 || render < 1)
        {
            throw new InvalidDataException("fovea_crop_px and fovea_render_px must both be set.");
        }
        float[] mean = Floats(root, "pixel_mean_xy", 2);
        float scale = Float(root, "pixel_scale_px");
        if (!float.IsFinite(mean[0]) || !float.IsFinite(mean[1]) || !float.IsFinite(scale) || scale <= 0)
        {
            throw new InvalidDataException("Pixel coordinates need a finite mean and a positive scale.");
        }
        int? shared = root.TryGetProperty("shared_action_token_count", out JsonElement s) && s.ValueKind == JsonValueKind.Number ? s.GetInt32() : null;
        int status = Int(root, "status_token_count", 1), hidden = Int(root, "pointer_head_hidden_size", 64);
        if (status < 1 || shared is < 1 || hidden < 1)
        {
            throw new InvalidDataException("Head token counts and the pointer width must be positive.");
        }
        return new DexterConfig
        {
            ChunkSize = chunk, HistoryRows = Int(root, "n_history_cursor_states", 1), ActionOffset = offset, ControlHz = hz,
            ClickHoldMs = Int(root, "click_hold_ms", 100), InputFrameStrideMs = Int(root, "input_frame_stride_ms", 0),
            FoveaCropPx = crop, FoveaRenderPx = render, MaxImagePixels = Int(root, "max_image_pixels", DefaultMaxImagePixels),
            PointerHiddenSize = hidden, StatusTokenCount = status, SharedActionTokenCount = shared,
            TokenizerMaxLength = Int(root, "tokenizer_max_length", 48), PixelMeanX = mean[0], PixelMeanY = mean[1], PixelScalePx = scale,
        };
    }

    private static int Int(JsonElement root, string name, int? fallback = null)
    {
        if (root.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int number))
        {
            return number;
        }
        return fallback ?? throw new InvalidDataException($"The Dexter config has no integer '{name}'.");
    }

    private static float Float(JsonElement root, string name)
    {
        if (root.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number)
        {
            return (float)value.GetDouble();
        }
        throw new InvalidDataException($"The Dexter config has no number '{name}'.");
    }

    private static float[] Floats(JsonElement root, string name, int count)
    {
        if (!root.TryGetProperty(name, out JsonElement value) || value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != count)
        {
            throw new InvalidDataException($"The Dexter config has no list '{name}' of {count} numbers.");
        }
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = (float)value[i].GetDouble();
        }
        return result;
    }

    private static void Pin(JsonElement root, string name, string expected)
    {
        if (root.TryGetProperty(name, out JsonElement value) && !(value.ValueKind == JsonValueKind.String && value.GetString() == expected))
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only '{expected}' is supported.");
        }
    }

    private static void Pin(JsonElement root, string name, int expected)
    {
        if (root.TryGetProperty(name, out JsonElement value) && !(value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int v) && v == expected))
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only {expected} is supported.");
        }
    }

    private static void PinNull(JsonElement root, string name, int? alternative = null)
    {
        if (root.TryGetProperty(name, out JsonElement value) && value.ValueKind != JsonValueKind.Null
            && !(alternative is int a && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int v) && v == a))
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {value}; only the shipped value is supported.");
        }
    }

    private static void PinFlag(JsonElement root, string name, bool expected, bool whenMissing)
    {
        bool actual = whenMissing;
        if (root.TryGetProperty(name, out JsonElement value))
        {
            actual = value.ValueKind == JsonValueKind.True;
            if (value.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
            {
                throw new InvalidDataException($"The Dexter config's {name} must be true or false.");
            }
        }
        if (actual != expected)
        {
            throw new InvalidDataException($"The Dexter config sets {name} to {(actual ? "true" : "false")}; only {(expected ? "true" : "false")} is supported.");
        }
    }
}
