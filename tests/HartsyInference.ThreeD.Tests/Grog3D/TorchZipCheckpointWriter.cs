using System.IO.Compression;
using System.Text;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>One float32 tensor of a test checkpoint; with <paramref name="Complex"/> the values are interleaved (re, im) pairs and <paramref name="Shape"/> counts complex elements.</summary>
internal sealed record TorchTensorData(long[] Shape, float[] Values, bool Complex = false);

/// <summary>Writes a modern torch zip checkpoint (<c>archive/data.pkl</c>, <c>archive/data/N</c>, <c>archive/version</c>) holding nested dicts of float32 tensors, the layout <c>torch.save</c> gives a
/// state dict, so a test can build the variants of a checkpoint (a second dict, a tampered buffer, a missing tensor) that the loader must refuse. Values are <see cref="TorchTensorData"/> or a
/// nested list of entries.</summary>
internal static class TorchZipCheckpointWriter
{
    /// <param name="omitStorage">Leave out every <c>archive/data/N</c> entry: the file has the tensor table and no data, so only a reader that checks the table first can refuse it for what it names.</param>
    internal static void Write(string path, IReadOnlyList<KeyValuePair<string, object>> root, bool omitStorage = false)
    {
        List<TorchTensorData> storages = [];
        using MemoryStream pickle = new();
        using (BinaryWriter w = new(pickle, Encoding.UTF8, leaveOpen: true))
        {
            w.Write([(byte)0x80, (byte)2]);
            WriteDict(w, root, storages);
            w.Write((byte)'.');
        }

        using FileStream file = File.Create(path);
        using ZipArchive zip = new(file, ZipArchiveMode.Create);
        AddEntry(zip, "archive/data.pkl", pickle.ToArray());
        AddEntry(zip, "archive/version", "3\n"u8.ToArray());
        for (int i = 0; i < storages.Count && !omitStorage; i++)
        {
            byte[] bytes = new byte[storages[i].Values.Length * sizeof(float)];
            Buffer.BlockCopy(storages[i].Values, 0, bytes, 0, bytes.Length);
            AddEntry(zip, $"archive/data/{i}", bytes);
        }
    }

    private static void AddEntry(ZipArchive zip, string name, byte[] bytes)
    {
        ZipArchiveEntry entry = zip.CreateEntry(name, CompressionLevel.NoCompression);
        using Stream s = entry.Open();
        s.Write(bytes);
    }

    private static void WriteDict(BinaryWriter w, IReadOnlyList<KeyValuePair<string, object>> entries, List<TorchTensorData> storages)
    {
        w.Write((byte)'}');
        if (entries.Count == 0)
        {
            return;
        }

        w.Write((byte)'(');
        foreach (KeyValuePair<string, object> entry in entries)
        {
            WriteString(w, entry.Key);
            switch (entry.Value)
            {
                case TorchTensorData tensor:
                    WriteTensor(w, tensor, storages);
                    break;
                case IReadOnlyList<KeyValuePair<string, object>> nested:
                    WriteDict(w, nested, storages);
                    break;
                default:
                    throw new ArgumentException($"'{entry.Key}' is neither a tensor nor a dict.", nameof(entries));
            }
        }

        w.Write((byte)'u');
    }

    private static void WriteTensor(BinaryWriter w, TorchTensorData tensor, List<TorchTensorData> storages)
    {
        long numel = tensor.Shape.Aggregate(1L, (a, b) => a * b);
        if (tensor.Values.Length != numel * (tensor.Complex ? 2 : 1))
        {
            throw new ArgumentException("The values do not fill the shape.", nameof(tensor));
        }

        string key = storages.Count.ToString(System.Globalization.CultureInfo.InvariantCulture);
        storages.Add(tensor);
        WriteGlobal(w, "torch._utils", "_rebuild_tensor_v2");
        w.Write((byte)'(');
        w.Write((byte)'(');
        WriteString(w, "storage");
        WriteGlobal(w, "torch", tensor.Complex ? "ComplexFloatStorage" : "FloatStorage");
        WriteString(w, key);
        WriteString(w, "cpu");
        WriteInt(w, (int)numel);
        w.Write((byte)'t');
        w.Write((byte)'Q');
        WriteInt(w, 0);
        WriteTuple(w, tensor.Shape);
        long[] stride = new long[tensor.Shape.Length];
        long running = 1;
        for (int d = stride.Length - 1; d >= 0; d--)
        {
            stride[d] = running;
            running *= tensor.Shape[d];
        }

        WriteTuple(w, stride);
        w.Write((byte)0x89);
        WriteGlobal(w, "collections", "OrderedDict");
        w.Write((byte)')');
        w.Write((byte)'R');
        w.Write((byte)'t');
        w.Write((byte)'R');
    }

    private static void WriteTuple(BinaryWriter w, long[] values)
    {
        w.Write((byte)'(');
        foreach (long v in values)
        {
            WriteInt(w, (int)v);
        }

        w.Write((byte)'t');
    }

    private static void WriteInt(BinaryWriter w, int value)
    {
        w.Write((byte)'J');
        w.Write(value);
    }

    private static void WriteString(BinaryWriter w, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        w.Write((byte)'X');
        w.Write(bytes.Length);
        w.Write(bytes);
    }

    private static void WriteGlobal(BinaryWriter w, string module, string name)
    {
        w.Write((byte)'c');
        w.Write(Encoding.ASCII.GetBytes(module + "\n" + name + "\n"));
    }
}
