using System.Text;
using HartsyInference.Core.Numerics;
using Xunit;

namespace HartsyInference.Core.Tests.Numerics;

/// <summary>Reading <c>.npy</c> files back: what <see cref="NpyFile.Float32"/> writes and what NumPy writes for float64.</summary>
[Trait("Category", "Unit")]
public sealed class NpyFileReadTests
{
    [Fact]
    public void ReadFloat64_RoundTripsWhatFloat32Writes()
    {
        float[] values = [1.5f, -2f, 0.25f, 8f, 100f, -0.5f];
        double[] read = NpyFile.ReadFloat64(NpyFile.Float32(values, [2, 3]), out int[] shape);
        Assert.Equal([2, 3], shape);
        Assert.Equal(values.Select(v => (double)v), read);

        double[] one = NpyFile.ReadFloat64(NpyFile.Float32(values, [6]), out int[] flat);
        Assert.Equal([6], flat);
        Assert.Equal(6, one.Length);

        double[] scalar = NpyFile.ReadFloat64(NpyFile.Float32([3f], []), out int[] none);
        Assert.Empty(none);
        Assert.Equal([3.0], scalar);
    }

    [Fact]
    public void ReadFloat64_RefusesANegativeDimension()
    {
        byte[] file = Build(1, "{'descr': '<f8', 'fortran_order': False, 'shape': (-2, 3), }", [1.0, 2.0, 3.0]);
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => NpyFile.ReadFloat64(file, out _));
        Assert.Contains("negative", ex.Message);
    }

    [Fact]
    public void ReadFloat64_ReadsAFloat64FileAndAVersion2Header()
    {
        double[] values = [0.1, 0.2, 0.3, 0.4];
        byte[] v1 = Build(1, "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 2), }", values);
        Assert.Equal(values, NpyFile.ReadFloat64(v1, out int[] shape));
        Assert.Equal([2, 2], shape);
        byte[] v2 = Build(2, "{'descr': '<f8', 'fortran_order': False, 'shape': (4,), }", values);
        Assert.Equal(values, NpyFile.ReadFloat64(v2, out shape));
        Assert.Equal([4], shape);
    }

    [Fact]
    public void ReadFloat64_RefusesWhatItDoesNotRead()
    {
        double[] values = [1, 2, 3, 4];
        Assert.Throws<InvalidDataException>(() => NpyFile.ReadFloat64("not a numpy file"u8, out _));
        Assert.Throws<InvalidDataException>(() => NpyFile.ReadFloat64(Build(1, "{'descr': '<i4', 'fortran_order': False, 'shape': (4,), }", values), out _));
        Assert.Throws<InvalidDataException>(() => NpyFile.ReadFloat64(Build(1, "{'descr': '<f8', 'fortran_order': True, 'shape': (2, 2), }", values), out _));
        Assert.Throws<InvalidDataException>(() => NpyFile.ReadFloat64(Build(1, "{'descr': '<f8', 'fortran_order': False, 'shape': (5, 2), }", values), out _));
    }

    private static byte[] Build(byte version, string dict, double[] values)
    {
        string header = dict.PadRight(((dict.Length + 12) / 64 + 1) * 64 - 11) + "\n";
        List<byte> file = [.. NpyFile.Magic.ToArray(), version, 0];
        if (version == 1)
            file.AddRange(BitConverter.GetBytes((ushort)header.Length));
        else
            file.AddRange(BitConverter.GetBytes((uint)header.Length));
        file.AddRange(Encoding.ASCII.GetBytes(header));
        foreach (double v in values)
            file.AddRange(BitConverter.GetBytes(v));
        return [.. file];
    }
}
