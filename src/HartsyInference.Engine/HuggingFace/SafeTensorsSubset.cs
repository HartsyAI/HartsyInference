using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace HartsyInference.Engine.HuggingFace;

/// <summary>The layout of a safetensors file that holds a few named tensors cut out of a larger one: where each tensor's bytes sit in
/// the source, and the exact header the cut-out file gets. The header is written here, not by a general writer, so the file's
/// bytes, and with them its pinned SHA-256, depend on nothing but the tensor names, their order, and the source's dtypes, shapes
/// and data.</summary>
/// <remarks>Layout: the 8-byte little-endian header length; a JSON object with one member per tensor in the order asked for, each
/// <c>{"dtype":…,"shape":[…],"data_offsets":[begin,end]}</c> with no whitespace and no <c>__metadata__</c>, padded with spaces to a
/// multiple of 8 bytes; then the tensors' bytes in the same order, back to back.</remarks>
public static class SafeTensorsSubset
{
    /// <summary>Largest source header read, the cap the reference safetensors implementation uses.</summary>
    public const long MaxHeaderBytes = 100L << 20;

    /// <summary>One tensor to copy: its bytes are <c>[SourceBegin, SourceEnd)</c> of the source's data section.</summary>
    public readonly record struct Slice(string Name, string DType, IReadOnlyList<long> Shape, long SourceBegin, long SourceEnd)
    {
        /// <summary>Byte length of the tensor.</summary>
        public long Length => SourceEnd - SourceBegin;
    }

    /// <summary>Finds <paramref name="names"/> in a source file's header JSON, in the order given.</summary>
    /// <exception cref="InvalidDataException">The header is not a safetensors header, or a name is missing, repeated or malformed.</exception>
    public static IReadOnlyList<Slice> Plan(ReadOnlyMemory<byte> sourceHeaderJson, IReadOnlyList<string> names, string source)
    {
        ArgumentNullException.ThrowIfNull(names);
        if (names.Count == 0)
            throw new ArgumentException("At least one tensor name is required.", nameof(names));
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(sourceHeaderJson);
        }
        catch (JsonException error)
        {
            throw new InvalidDataException($"'{source}' does not start with a safetensors header: {error.Message}", error);
        }
        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException($"'{source}' does not start with a safetensors header.");
            List<Slice> slices = new(names.Count);
            HashSet<string> seen = new(StringComparer.Ordinal);
            foreach (string name in names)
            {
                if (!seen.Add(name))
                    throw new InvalidDataException($"Tensor '{name}' is asked for twice from '{source}'.");
                if (name == "__metadata__" || !document.RootElement.TryGetProperty(name, out JsonElement entry)
                    || entry.ValueKind != JsonValueKind.Object)
                    throw new InvalidDataException($"'{source}' holds no tensor named '{name}'.");
                if (!entry.TryGetProperty("dtype", out JsonElement dtype) || dtype.ValueKind != JsonValueKind.String
                    || !entry.TryGetProperty("shape", out JsonElement shape) || shape.ValueKind != JsonValueKind.Array
                    || !entry.TryGetProperty("data_offsets", out JsonElement offsets) || offsets.ValueKind != JsonValueKind.Array
                    || offsets.GetArrayLength() != 2)
                    throw new InvalidDataException($"Tensor '{name}' of '{source}' has a malformed header entry.");
                long begin = offsets[0].GetInt64(), end = offsets[1].GetInt64();
                if (begin < 0 || end < begin)
                    throw new InvalidDataException($"Tensor '{name}' of '{source}' has data offsets [{begin}, {end}].");
                long[] dims = [.. shape.EnumerateArray().Select(dim => dim.GetInt64())];
                slices.Add(new Slice(name, dtype.GetString()!, dims, begin, end));
            }
            return slices;
        }
    }

    /// <summary>The cut-out file's leading bytes: the length prefix and the padded header for <paramref name="slices"/> in order.</summary>
    public static byte[] BuildPrologue(IReadOnlyList<Slice> slices)
    {
        ArgumentNullException.ThrowIfNull(slices);
        StringBuilder json = new("{");
        long offset = 0;
        for (int i = 0; i < slices.Count; i++)
        {
            Slice slice = slices[i];
            if (i > 0) json.Append(',');
            json.Append('"').Append(JsonEncodedText.Encode(slice.Name).ToString())
                .Append("\":{\"dtype\":\"").Append(JsonEncodedText.Encode(slice.DType).ToString())
                .Append("\",\"shape\":[").AppendJoin(',', slice.Shape)
                .Append("],\"data_offsets\":[").Append(offset).Append(',').Append(offset + slice.Length).Append("]}");
            offset += slice.Length;
        }
        json.Append('}');
        byte[] header = Encoding.UTF8.GetBytes(json.ToString());
        int padded = (header.Length + 7) / 8 * 8;
        byte[] prologue = new byte[8 + padded];
        BinaryPrimitives.WriteUInt64LittleEndian(prologue, (ulong)padded);
        header.CopyTo(prologue, 8);
        prologue.AsSpan(8 + header.Length).Fill((byte)' ');
        return prologue;
    }
}
