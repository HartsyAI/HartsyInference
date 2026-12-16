using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace HartsyInference.Core.Numerics;

/// <summary>NumPy <c>.npy</c> v1.0 files of little-endian float32 in C order.</summary>
public static class NpyFile
{
    /// <summary>The six bytes every <c>.npy</c> file starts with.</summary>
    public static ReadOnlySpan<byte> Magic => [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    /// <summary>Reads a little-endian float32 or float64 <c>.npy</c> file in C order (format versions 1 to 3) into float64 values.</summary>
    /// <param name="file">The whole file.</param>
    /// <param name="shape">The array's dimensions; empty for a scalar.</param>
    /// <exception cref="InvalidDataException">The bytes are not such a file (another dtype, Fortran order, a truncated body).</exception>
    public static double[] ReadFloat64(ReadOnlySpan<byte> file, out int[] shape)
    {
        if (file.Length < 10 || !file[..Magic.Length].SequenceEqual(Magic))
            throw new InvalidDataException("Not a NumPy .npy file (missing the magic bytes).");
        byte major = file[6];
        if (major is < 1 or > 3)
            throw new InvalidDataException($"Unsupported .npy format version {major}.");
        int lengthSize = major == 1 ? 2 : 4;
        int headerLength = major == 1 ? BinaryPrimitives.ReadUInt16LittleEndian(file[8..]) : checked((int)BinaryPrimitives.ReadUInt32LittleEndian(file[8..]));
        int bodyStart = 8 + lengthSize + headerLength;
        if (bodyStart > file.Length)
            throw new InvalidDataException("The .npy header runs past the end of the file.");
        string header = Encoding.Latin1.GetString(file.Slice(8 + lengthSize, headerLength));
        string descr = HeaderValue(header, "descr");
        if (descr is not ("<f4" or "<f8"))
            throw new InvalidDataException($"Only little-endian float32 and float64 .npy files are read, this one is '{descr}'.");
        if (HeaderValue(header, "fortran_order") != "False")
            throw new InvalidDataException("A Fortran-ordered .npy file is not read; save it in C order.");
        string tuple = HeaderValue(header, "shape").Trim('(', ')');
        List<int> dimensions = [];
        foreach (string part in tuple.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int dimension = int.Parse(part, CultureInfo.InvariantCulture);
            if (dimension < 0)
                throw new InvalidDataException($"The .npy shape has a negative dimension ({dimension}).");
            dimensions.Add(dimension);
        }
        shape = [.. dimensions];
        long count = 1;
        foreach (int dimension in shape)
            count = checked(count * dimension);
        int width = descr == "<f4" ? sizeof(float) : sizeof(double);
        if (file.Length - bodyStart < count * width)
            throw new InvalidDataException($"The .npy body holds {file.Length - bodyStart} bytes, a {string.Join('x', shape)} array needs {count * width}.");
        double[] values = new double[count];
        ReadOnlySpan<byte> body = file[bodyStart..];
        for (int i = 0; i < values.Length; i++)
            values[i] = width == sizeof(float) ? BinaryPrimitives.ReadSingleLittleEndian(body[(i * width)..]) : BinaryPrimitives.ReadDoubleLittleEndian(body[(i * width)..]);
        return values;
    }

    private static string HeaderValue(string header, string key)
    {
        int at = header.IndexOf($"'{key}':", StringComparison.Ordinal);
        if (at < 0)
            throw new InvalidDataException($"The .npy header has no '{key}'.");
        int start = at + key.Length + 3;
        while (start < header.Length && header[start] == ' ')
            start++;
        if (header[start] == '(')
            return header[start..(header.IndexOf(')', start) + 1)];
        int end = header.IndexOfAny([',', '}'], start);
        return header[start..end].Trim().Trim('\'');
    }

    /// <summary>The file bytes of <paramref name="values"/> under <paramref name="shape"/>; an empty shape is a scalar of one value.</summary>
    public static byte[] Float32(ReadOnlySpan<float> values, ReadOnlySpan<int> shape)
    {
        long count = 1;
        StringBuilder dimensions = new();
        foreach (int dimension in shape)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(dimension, nameof(shape));
            count *= dimension;
            if (dimensions.Length > 0)
                dimensions.Append(", ");
            dimensions.Append(dimension.ToString(CultureInfo.InvariantCulture));
        }
        if (count != values.Length)
            throw new ArgumentException($"Shape ({dimensions}) holds {count} values but the data has {values.Length}.", nameof(values));
        // Python spells a one-element tuple with a trailing comma.
        string dict = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({dimensions}{(shape.Length == 1 ? "," : "")}), }}";
        // magic (6) + version (2) + header length (2) + header, padded with spaces and a newline to a multiple of 64.
        int unpadded = Magic.Length + 2 + 2 + dict.Length + 1;
        int padding = (64 - unpadded % 64) % 64;
        string header = dict + new string(' ', padding) + "\n";
        int payload = Magic.Length + 4 + header.Length;
        byte[] file = new byte[payload + values.Length * sizeof(float)];
        Magic.CopyTo(file);
        file[6] = 1;
        file[7] = 0;
        BinaryPrimitives.WriteUInt16LittleEndian(file.AsSpan(8), checked((ushort)header.Length));
        Encoding.ASCII.GetBytes(header, file.AsSpan(10));
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.AsBytes(values).CopyTo(file.AsSpan(payload));
        }
        else
        {
            for (int i = 0; i < values.Length; i++)
                BinaryPrimitives.WriteSingleLittleEndian(file.AsSpan(payload + i * sizeof(float)), values[i]);
        }
        return file;
    }
}
