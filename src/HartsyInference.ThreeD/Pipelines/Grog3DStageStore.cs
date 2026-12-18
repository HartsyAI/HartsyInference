using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>The results of a Grog3D run's stages in a scratch folder, one safetensors file per stage (<c>meta</c>, <c>scene</c>, <c>tokens</c>, <c>structure</c>, <c>geometry</c>), written through
/// <see cref="SafeTensorsStreamWriter"/> (staged file, then move). Every file records the digest and the readable settings of the run that made it in its <c>__metadata__</c>
/// (<see cref="Grog3DStageKey"/>); a file of another run, a file that is not one of ours and a file that is cut short are refused with a message that says which.</summary>
public sealed class Grog3DStageStore
{
    /// <summary>Cube, view count, confident points and seed.</summary>
    public const string Meta = "meta";

    /// <summary>The points packed per voxel of both lattices and the camera tokens.</summary>
    public const string Scene = "scene";

    /// <summary>The DINOv3 tokens of the photos.</summary>
    public const string Tokens = "tokens";

    /// <summary>The sampled structure latent and its occupied cells.</summary>
    public const string Structure = "structure";

    /// <summary>The sampled shape latent.</summary>
    public const string Geometry = "geometry";

    /// <summary>The file layout; part of every digest, so a change of layout refuses the old files.</summary>
    public const int Format = 1;

    private const string DigestKey = "grog3d.digest", SettingsKey = "grog3d.settings", FormatKey = "grog3d.format";

    /// <summary>The folder, created if missing.</summary>
    public string Folder { get; }

    /// <summary>A store over <paramref name="folder"/>.</summary>
    public Grog3DStageStore(string folder)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        Folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(Folder);
    }

    /// <summary>The file of <paramref name="stage"/>.</summary>
    public string PathOf(string stage) => Path.Combine(Folder, stage + ".safetensors");

    /// <summary>Whether <paramref name="stage"/> has a file.</summary>
    public bool Has(string stage) => File.Exists(PathOf(stage));

    /// <summary>Writes <paramref name="arrays"/> (<c>float[]</c> and <c>int[]</c> only) as the result of <paramref name="stage"/>, replacing an earlier one. The file appears whole or not at all.</summary>
    public void Save(string stage, IReadOnlyDictionary<string, Array> arrays, Grog3DStageKey key)
    {
        ArgumentNullException.ThrowIfNull(arrays);
        List<SafeTensorsStreamWriter.Entry> entries = [];
        foreach ((string name, Array array) in arrays)
        {
            DType type = array switch
            {
                float[] => DType.F32,
                int[] => DType.I32,
                _ => throw new ArgumentException($"Stage array '{name}' is a {array.GetType().Name}; only float[] and int[] are stored.", nameof(arrays)),
            };
            if (array.Length == 0)
            {
                throw new ArgumentException($"Stage array '{name}' is empty; a stage file holds no empty array.", nameof(arrays));
            }

            Array source = array;
            entries.Add(new SafeTensorsStreamWriter.Entry(name, type, new TensorShape(source.Length), () =>
            {
                Tensor tensor = new(new TensorShape(source.Length), type);
                if (source is float[] floats)
                {
                    floats.CopyTo(tensor.AsSpan<float>());
                }
                else
                {
                    ((int[])source).CopyTo(tensor.AsSpan<int>());
                }

                return (tensor, true);
            }));
        }

        SafeTensorsStreamWriter.Write(PathOf(stage), entries, new Dictionary<string, string>
        {
            [FormatKey] = Format.ToString(System.Globalization.CultureInfo.InvariantCulture),
            [DigestKey] = key.Digest,
            [SettingsKey] = key.Settings,
        });
    }

    /// <summary>Refuses the file of <paramref name="stage"/> unless it is ours and was made from <paramref name="key"/>; reads the header only.</summary>
    public void Check(string stage, Grog3DStageKey key) => ReadHeader(stage, key);

    /// <summary>The arrays of <paramref name="stage"/>, refused unless the file was made from <paramref name="key"/>.</summary>
    /// <exception cref="HartsyInferenceException">No such file, not a Grog3D stage file, cut short or damaged, or made from other inputs.</exception>
    public Dictionary<string, Array> Load(string stage, Grog3DStageKey key)
    {
        SafeTensorHeader header = ReadHeader(stage, key);
        string path = PathOf(stage);
        try
        {
            using SafeTensorsLoader loader = new();
            loader.Load(path);
            Dictionary<string, Array> arrays = new(header.Tensors.Count);
            foreach ((string name, SafeTensorDescriptor descriptor) in header.Tensors)
            {
                using Tensor tensor = loader.GetTensor(name);
                if (descriptor.DType == DType.F32)
                {
                    arrays[name] = tensor.AsReadOnlySpan<float>().ToArray();
                }
                else if (descriptor.DType == DType.I32)
                {
                    arrays[name] = tensor.AsReadOnlySpan<int>().ToArray();
                }
                else
                {
                    throw new HartsyInferenceException($"'{path}' holds '{name}' as {descriptor.DType}; a stage file holds float32 and int32 only.");
                }
            }

            return arrays;
        }
        catch (Exception exception) when (exception is not OperationCanceledException)
        {
            throw new HartsyInferenceException($"'{path}' is damaged ({exception.GetType().Name}: {exception.Message}); delete it to run the stage again.", exception);
        }
    }

    private SafeTensorHeader ReadHeader(string stage, Grog3DStageKey key)
    {
        string path = PathOf(stage);
        if (!File.Exists(path))
        {
            throw new HartsyInferenceException($"The stage store '{Folder}' has no '{stage}' result.");
        }

        SafeTensorHeader header;
        try
        {
            header = SafeTensorHeaderReader.Read(path);
        }
        catch (Exception exception) when (exception is not OperationCanceledException)
        {
            throw new HartsyInferenceException($"'{path}' is not a whole Grog3D stage file ({exception.GetType().Name}: {exception.Message}).", exception);
        }

        IReadOnlyDictionary<string, string>? metadata = header.Metadata;
        if (metadata is null || !metadata.TryGetValue(DigestKey, out string? digest) || !metadata.TryGetValue(FormatKey, out string? format))
        {
            throw new HartsyInferenceException($"'{path}' is not a Grog3D stage file: it records no run digest.");
        }

        if (format != Format.ToString(System.Globalization.CultureInfo.InvariantCulture) || digest != key.Digest)
        {
            string made = metadata.TryGetValue(SettingsKey, out string? settings) ? settings : "unknown settings";
            throw new HartsyInferenceException(
                $"The stage file '{path}' was made by another run ({made}); this run is ({key.Settings}). Use an empty folder for a new run, or the same photos, seed, steps and weights.");
        }

        return header;
    }
}
