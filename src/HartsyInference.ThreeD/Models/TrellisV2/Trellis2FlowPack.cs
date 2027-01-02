using HartsyInference.Core.Exceptions;
using HartsyInference.ModelAssets.SafeTensors;
using static HartsyInference.ThreeD.Models.TrellisV2.Trellis2ModelFiles;

namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>ComfyUI's grouped diffusion checkpoint. The normal per-stage JSON names select a group,
/// keeping the pipeline configs and the independent decoders identical to a split install.</summary>
internal sealed class Trellis2FlowPack
{
    private static readonly Dictionary<string, string> Prefixes = new(StringComparer.Ordinal)
    {
        [StructureFlowFile] = "structure_model.",
        [ShapeFlow512File] = "img2shape_512.",
        [ShapeFlow1024File] = "img2shape.",
        [TextureFlow1024File] = "shape2txt.",
        [TextureFlow512File] = "shape2txt.",
    };

    private readonly Dictionary<string, (string Path, long Bytes)> _groups = new(StringComparer.Ordinal);

    /// <summary>Whether a catalog filename identifies one of the flow weights.</summary>
    internal static bool IsFlow(string file) => Prefixes.ContainsKey(file);

    /// <summary>Physical file for inventory. A missing group in a packed install never falls back to a split file.</summary>
    internal string? PathFor(string file) => _groups.GetValueOrDefault(file).Path;

    /// <summary>Count each group's bytes, including the file header once. A zero size signals a broken install to Swarm.</summary>
    internal long SizeOf(string file) => _groups[file].Bytes;

    /// <summary>Locate a packed install using headers only. Null leaves legacy directories unchanged.</summary>
    internal static Trellis2FlowPack? Find(string folder, bool pixal)
    {
        string primary = Path.Combine(folder, pixal ? "pixal3d-fp8.safetensors" : "trellis2-fp8.safetensors");
        string second = Path.Combine(folder, pixal ? "pixal3d-bf16.safetensors" : "trellis2-fp8-tex512.safetensors");
        bool first = File.Exists(primary), other = File.Exists(second);
        if (!first && !other)
            return null;
        if (pixal && first && other)
            throw new HartsyInferenceException($"Both Pixal3D BF16 and FP8 packs are installed in '{folder}'. Use a separate folder for each.");

        Trellis2FlowPack pack = new();
        if (first)
            pack.Index(primary, texture512: false);
        if (other)
            pack.Index(second, texture512: !pixal);
        return pack;
    }

    private void Index(string path, bool texture512)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        if ((header.Metadata?.GetValueOrDefault("is_512") == "1") != texture512)
            throw new HartsyInferenceException($"ComfyUI texture resolution metadata 'is_512' disagrees with '{path}'.");
        long overhead = header.DataStart;
        int matched = 0;
        foreach ((string file, string prefix) in Prefixes)
        {
            if ((file == TextureFlow512File) != texture512)
                continue;
            long bytes = 0;
            foreach ((string key, SafeTensorDescriptor tensor) in header.Tensors)
            {
                if (key.StartsWith(prefix, StringComparison.Ordinal))
                {
                    matched++;
                    bytes += tensor.ByteLength;
                }
            }
            if (bytes > 0 && header.Tensors.ContainsKey(prefix + "input_layer.weight")
                && header.Tensors.ContainsKey(prefix + "blocks.0.self_attn.to_qkv.weight") && header.Tensors.ContainsKey(prefix + "out_layer.weight"))
            {
                _groups.Add(file, (path, bytes + overhead));
                overhead = 0;
            }
        }
        if (matched != header.Tensors.Count)
            throw new HartsyInferenceException($"Unexpected tensor group in ComfyUI flow pack '{path}'.");
    }

    /// <summary>The per-stage config for a packed group or the ordinary checkpoint in a split install.</summary>
    internal static string Candidate(Trellis2FlowPack? pack, string dir, string file) => pack is null
        ? Path.Combine(dir, file) : pack.PathFor(file) is null ? string.Empty : Path.Combine(dir, Path.ChangeExtension(file, ".json"));

    /// <summary>Resolve a stage config to the corresponding pack and exact key prefix.</summary>
    internal static (string Path, string Prefix) Source(string sidecar, bool pixal)
    {
        string file = Path.ChangeExtension(Path.GetFileName(sidecar), ".safetensors");
        string dir = Path.GetDirectoryName(Path.GetFullPath(sidecar))!;
        string path = Find(dir, pixal)?.PathFor(file)
            ?? throw new FileNotFoundException($"No ComfyUI flow group for '{sidecar}' in '{dir}'.");
        return (path, Prefixes[file]);
    }
}
