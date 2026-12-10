using System.Buffers.Binary;
using System.Text.RegularExpressions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>A folder of <c>.npy</c> files written by <c>tests/python-reference/dump_depth_anything3.py</c> (the dump's <c>.npz</c> unzipped). Test support only.</summary>
internal sealed class Da3ReferenceDump
{
    private static readonly Regex Shape = new(@"'shape':\s*\(([^)]*)\)", RegexOptions.CultureInvariant);
    private readonly string _directory;

    /// <param name="marker">Any file in the folder, which is how an environment variable names it.</param>
    public Da3ReferenceDump(string marker) => _directory = Path.GetDirectoryName(Path.GetFullPath(marker))!;

    /// <summary>The float32 array <paramref name="name"/> with its shape.</summary>
    public float[] Read(string name, out long[] shape)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(_directory, name + ".npy"));
        int headerLength = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
        string header = System.Text.Encoding.ASCII.GetString(bytes, 10, headerLength);
        if (!header.Contains("'<f4'")) throw new InvalidDataException($"{name}.npy is not little-endian float32: {header}");
        string dims = Shape.Match(header).Groups[1].Value;
        shape = [.. dims.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(long.Parse)];
        float[] values = new float[(bytes.Length - 10 - headerLength) / 4];
        Buffer.BlockCopy(bytes, 10 + headerLength, values, 0, values.Length * 4);
        return values;
    }

    public float[] Read(string name) => Read(name, out _);

    public bool Has(string name) => File.Exists(Path.Combine(_directory, name + ".npy"));

    /// <summary>An integer scalar or vector array (int64), such as <c>C_perm</c> or <c>C_b_idx</c>.</summary>
    public long[] ReadInts(string name)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(_directory, name + ".npy"));
        int headerLength = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
        long[] values = new long[(bytes.Length - 10 - headerLength) / 8];
        Buffer.BlockCopy(bytes, 10 + headerLength, values, 0, values.Length * 8);
        return values;
    }

    /// <summary>The array as an F32 tensor.</summary>
    public Tensor ReadTensor(string name)
    {
        float[] values = Read(name, out long[] shape);
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }
}
