using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace HartsyInference.ModelAssets.Quant;

/// <summary>A ComfyUI <c>{layer}.comfy_quant</c> blob: a tiny U8 tensor holding the UTF-8 JSON that declares how that one layer was quantized.</summary>
/// <remarks><para>The per-layer blob is authoritative, not the file-level <c>__metadata__._quantization_metadata</c> mirror: re-quants of the same model skip different layer sets (the official Lightricks LTX 2.5 build and <c>DmitryDB/LTX-2.5-ComfyUI-Quants</c> disagree), and a loader that reads the file-level copy would apply one layer's format to another's weight.</para>
/// <para>Observed shapes: <c>{"format":"float8_e4m3fn"}</c>, <c>{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"per_row":true}</c>, <c>{"format":"nvfp4"}</c>. ComfyUI also reads <c>convrot</c>/<c>convrot_groupsize</c> out of a nested <c>params</c> object, so both spellings are accepted.</para></remarks>
public sealed record ComfyQuantDescriptor
{
    /// <summary>Key suffix carrying the descriptor.</summary>
    public const string Suffix = ".comfy_quant";

    /// <summary>ComfyUI's format name — the key into its own <c>QUANT_ALGOS</c> table.</summary>
    public required string Format { get; init; }

    /// <summary>Hadamard rotation group size, or 0 when this layer was quantized unrotated.</summary>
    public int ConvRotGroupSize { get; init; }

    /// <summary>The layer opts out of the quantized GEMM and must be dequantized first.</summary>
    /// <remarks>ComfyUI honours this per layer (<c>ops.py</c> <c>_full_precision_mm_config</c>); MiniMax-H3's <c>mlp.fc2</c> is the known case, and dropping it silently costs accuracy with no error.</remarks>
    public bool FullPrecisionMatMul { get; init; }

    /// <summary>Weights per scale group for grouped formats (<c>asym_w4a8_int8</c>: <c>group_size</c>), or 0 when the
    /// descriptor names none.</summary>
    public int GroupSize { get; init; }

    /// <summary>ComfyUI's default <c>group_size</c> for the grouped formats (<c>ops.py</c>), used when a descriptor names none.</summary>
    public const int DefaultGroupSize = 16;

    /// <summary><see cref="GroupSize"/>, or <see cref="DefaultGroupSize"/> when the descriptor names none, as ComfyUI loads it.</summary>
    public int EffectiveGroupSize => GroupSize > 0 ? GroupSize : DefaultGroupSize;

    /// <summary><see cref="TryParse(ReadOnlySpan{byte})"/> over a fixed-width U8 blob, ignoring the trailing NUL padding one can carry.</summary>
    public static ComfyQuantDescriptor? TryParsePadded(ReadOnlySpan<byte> blob)
    {
        int end = blob.Length;
        while (end > 0 && blob[end - 1] == 0) end--;
        return TryParse(blob[..end]);
    }

    /// <summary>Parses the blob, or returns null when it is not a descriptor tensor or its JSON is unreadable.</summary>
    public static ComfyQuantDescriptor? TryParse(ReadOnlySpan<byte> json)
    {
        if (json.Length is <= 0 or > 4096) return null;
        try
        {
            using JsonDocument doc = JsonDocument.Parse(Encoding.UTF8.GetString(json));
            JsonElement root = doc.RootElement;
            // ValueKind is checked before GetString: on a non-string `format` that accessor throws
            // InvalidOperationException, which is not a JsonException and would escape as a load crash.
            if (root.ValueKind != JsonValueKind.Object || !root.TryGetProperty("format", out JsonElement formatElement)
                || formatElement.ValueKind != JsonValueKind.String || formatElement.GetString() is not string format)
            {
                return null;
            }

            root.TryGetProperty("params", out JsonElement parameters);
            bool convrot = ReadBool(root, parameters, "convrot");
            return new ComfyQuantDescriptor
            {
                Format = format,
                ConvRotGroupSize = convrot ? ReadInt(root, parameters, "convrot_groupsize", 256) : 0,
                FullPrecisionMatMul = ReadBool(root, parameters, "full_precision_matrix_mult"),
                GroupSize = ReadInt(root, parameters, "group_size", 0),
            };
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>Reads a descriptor already parsed as a JSON node (a layer config out of a file's <c>__metadata__</c>), with the same rules as the byte overload.</summary>
    public static ComfyQuantDescriptor? TryParse(JsonNode? node)
    {
        if (node is not JsonObject root || root["format"] is not JsonValue formatValue
            || formatValue.GetValueKind() != JsonValueKind.String || !formatValue.TryGetValue(out string? format) || format is null)
        {
            return null;
        }

        JsonObject? parameters = root["params"] as JsonObject;
        bool convrot = ReadBool(root, parameters, "convrot");
        return new ComfyQuantDescriptor
        {
            Format = format,
            ConvRotGroupSize = convrot ? ReadInt(root, parameters, "convrot_groupsize", 256) : 0,
            FullPrecisionMatMul = ReadBool(root, parameters, "full_precision_matrix_mult"),
            GroupSize = ReadInt(root, parameters, "group_size", 0),
        };
    }

    private static bool ReadBool(JsonObject root, JsonObject? parameters, string name)
    {
        if (root[name] is JsonValue value && value.GetValueKind() is JsonValueKind.True or JsonValueKind.False)
            return value.GetValue<bool>();
        if (parameters?[name] is JsonValue nested && nested.GetValueKind() is JsonValueKind.True or JsonValueKind.False)
            return nested.GetValue<bool>();
        return false;
    }

    private static int ReadInt(JsonObject root, JsonObject? parameters, string name, int fallback)
    {
        if (root[name] is JsonValue value && value.GetValueKind() == JsonValueKind.Number && value.TryGetValue(out int parsed))
            return parsed;
        if (parameters?[name] is JsonValue nested && nested.GetValueKind() == JsonValueKind.Number && nested.TryGetValue(out int nestedParsed))
            return nestedParsed;
        return fallback;
    }

    private static bool ReadBool(JsonElement root, JsonElement parameters, string name)
    {
        if (root.TryGetProperty(name, out JsonElement value) && value.ValueKind is JsonValueKind.True or JsonValueKind.False)
            return value.GetBoolean();
        if (parameters.ValueKind == JsonValueKind.Object && parameters.TryGetProperty(name, out JsonElement nested)
            && nested.ValueKind is JsonValueKind.True or JsonValueKind.False)
        {
            return nested.GetBoolean();
        }
        return false;
    }

    private static int ReadInt(JsonElement root, JsonElement parameters, string name, int fallback)
    {
        if (root.TryGetProperty(name, out JsonElement value) && value.TryGetInt32(out int parsed))
            return parsed;
        if (parameters.ValueKind == JsonValueKind.Object && parameters.TryGetProperty(name, out JsonElement nested)
            && nested.TryGetInt32(out int nestedParsed))
        {
            return nestedParsed;
        }
        return fallback;
    }

    /// <summary>The bytes a <c>.comfy_quant</c> companion holds. Written as a U8 tensor beside the weight, which is
    /// how ComfyUI stores it — the per-layer blob is authoritative, not the file-level metadata mirror.</summary>
    public byte[] Serialize()
    {
        // Key names are ComfyUI's, not ours: TryParse above was written against real published files, so this is
        // the shape that round-trips through it AND through ComfyUI. `convrot` is the gate — a groupsize without
        // it reads back as 0.
        Dictionary<string, object> fields = new(StringComparer.Ordinal) { ["format"] = Format };
        if (ConvRotGroupSize > 0)
        {
            fields["convrot"] = true;
            fields["convrot_groupsize"] = ConvRotGroupSize;
        }
        if (FullPrecisionMatMul) fields["full_precision_matrix_mult"] = true;
        if (GroupSize > 0) fields["group_size"] = GroupSize;
        return System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(fields);
    }
}
