using System.Runtime.InteropServices;
using System.Text;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>A folder where the stages of a Grog3D reconstruction keep their results (one file per stage), so a later run starts at the first stage whose file is missing: a failure in the
/// shape decoder does not cost the flows again, and the same files can go to a bigger card. A stage file holds named <see cref="float"/> and <see cref="int"/> arrays. Files are written
/// to a temporary name and renamed, so a file that exists is whole.
/// <para>The stage files are scratch data of one scene and one seed: they are not versioned, and a folder is not shared between scenes.</para></summary>
public sealed class Grog3DStageStore
{
    /// <summary>The scene's cube, photo count, confident pixels and seed.</summary>
    public const string Meta = "meta";

    /// <summary>The points of both lattices and the camera tokens.</summary>
    public const string Scene = "scene";

    /// <summary>The DINOv3 tokens of every view.</summary>
    public const string Tokens = "tokens";

    /// <summary>The sampled structure latent and the occupied cells it decoded to.</summary>
    public const string Structure = "structure";

    /// <summary>The sampled shape latent over the occupied cells.</summary>
    public const string Geometry = "geometry";

    private const uint Magic = 0x41533348;   // "H3SA"
    private const byte Floats = 0, Ints = 1;

    /// <summary>The folder, created when the store is.</summary>
    public string Folder { get; }

    /// <summary>A store in <paramref name="folder"/>, which is created when missing.</summary>
    public Grog3DStageStore(string folder)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        Folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(Folder);
    }

    /// <summary>The file of <paramref name="stage"/>.</summary>
    public string PathOf(string stage) => Path.Combine(Folder, stage + ".h3sa");

    /// <summary>Whether <paramref name="stage"/> has a result.</summary>
    public bool Has(string stage) => File.Exists(PathOf(stage));

    /// <summary>Writes the arrays of <paramref name="stage"/>, replacing an earlier result.</summary>
    /// <param name="arrays">Each value is a <see cref="float"/> or an <see cref="int"/> array.</param>
    public void Save(string stage, IReadOnlyDictionary<string, Array> arrays)
    {
        ArgumentNullException.ThrowIfNull(arrays);
        string path = PathOf(stage), temporary = path + ".tmp";
        using (FileStream stream = File.Create(temporary))
        using (BinaryWriter writer = new(stream, Encoding.UTF8))
        {
            writer.Write(Magic);
            writer.Write(arrays.Count);
            foreach ((string name, Array array) in arrays)
            {
                writer.Write(name);
                switch (array)
                {
                    case float[] floats:
                        writer.Write(Floats);
                        writer.Write((long)floats.Length);
                        writer.Write(MemoryMarshal.AsBytes<float>(floats));
                        break;
                    case int[] ints:
                        writer.Write(Ints);
                        writer.Write((long)ints.Length);
                        writer.Write(MemoryMarshal.AsBytes<int>(ints));
                        break;
                    default:
                        throw new ArgumentException($"Stage array '{name}' is a {array.GetType().Name}; only float[] and int[] are stored.", nameof(arrays));
                }
            }
        }

        File.Move(temporary, path, overwrite: true);
    }

    /// <summary>The arrays of <paramref name="stage"/>.</summary>
    /// <exception cref="HartsyInferenceException">The stage has no result, or its file is not a stage file.</exception>
    public Dictionary<string, Array> Load(string stage)
    {
        string path = PathOf(stage);
        if (!File.Exists(path))
        {
            throw new HartsyInferenceException($"The stage store '{Folder}' has no '{stage}' result.");
        }

        using FileStream stream = File.OpenRead(path);
        using BinaryReader reader = new(stream, Encoding.UTF8);
        if (stream.Length < 8 || reader.ReadUInt32() != Magic)
        {
            throw new HartsyInferenceException($"'{path}' is not a Grog3D stage file.");
        }

        int count = reader.ReadInt32();
        Dictionary<string, Array> arrays = new(count);
        for (int i = 0; i < count; i++)
        {
            string name = reader.ReadString();
            byte kind = reader.ReadByte();
            long length = reader.ReadInt64();
            if (length < 0 || length > int.MaxValue || length * 4 > stream.Length - stream.Position)
            {
                throw new HartsyInferenceException($"'{path}' is cut short or damaged at '{name}'.");
            }

            Array array = kind == Floats ? new float[length] : kind == Ints ? new int[length] : throw new HartsyInferenceException($"'{path}' holds an unknown array kind at '{name}'.");
            Span<byte> bytes = kind == Floats ? MemoryMarshal.AsBytes(((float[])array).AsSpan()) : MemoryMarshal.AsBytes(((int[])array).AsSpan());
            stream.ReadExactly(bytes);
            arrays[name] = array;
        }

        return arrays;
    }
}
