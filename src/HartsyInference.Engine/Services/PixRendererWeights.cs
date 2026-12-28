using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Services;

/// <summary>Owns the original streaming checkpoint mappings and the small widened vectors of the Wan backbone.</summary>
internal sealed class PixRendererWeights : IDisposable
{
    private readonly List<ShardedSafeTensorSet> _files = [];
    private readonly List<Tensor> _views = [];

    /// <summary>Read one component-prefixed file or the original snapshot. Appearance is used only for a supplied image.</summary>
    internal PixRendererWeights(string directory, bool appearance, CancellationToken cancel)
    {
        string stream = Path.Combine(directory, "streaming");
        try
        {
            cancel.ThrowIfCancellationRequested();
            string single = File.Exists(directory) ? directory : Path.Combine(directory, "pixrenderer-bf16.safetensors");
            if (File.Exists(single))
            {
                if (Directory.Exists(stream))
                    throw new InvalidDataException("Specify the PixRenderer file explicitly when a streaming snapshot is also present.");
                ShardedSafeTensorSet packed = Open([single], 828 + 92 + 68 + 86, cancel);
                Transformer = Read(packed, "transformer.", 828, DType.BF16, cancel, mapWan: true);
                ValidateTransformer(Transformer);
                Structure = Read(packed, "structure_encoder.", 92, DType.BF16, cancel);
                Readout = Read(packed, "readout.", 68, DType.F32, cancel);
                Dictionary<string, Tensor> encoder = Read(packed, "appearance_encoder.", 86, DType.BF16, cancel);
                if (appearance)
                    Appearance = encoder;
                return;
            }
            Transformer = Read([
                Path.Combine(stream, "transformer-00001-of-00003.safetensors"),
                Path.Combine(stream, "transformer-00002-of-00003.safetensors"),
                Path.Combine(stream, "transformer-00003-of-00003.safetensors"),
            ], 828, DType.BF16, cancel, mapWan: true);
            ValidateTransformer(Transformer);
            Structure = Read([Path.Combine(stream, "structure_encoder.safetensors")], 92, DType.BF16, cancel);
            Readout = Read([Path.Combine(stream, "readout.safetensors")], 68, DType.F32, cancel);
            if (appearance)
                Appearance = Read([Path.Combine(directory, "encoders", "appearance_encoder.safetensors")], 86, DType.BF16, cancel);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    internal IReadOnlyDictionary<string, Tensor> Transformer { get; }
    internal IReadOnlyDictionary<string, Tensor> Structure { get; }
    internal IReadOnlyDictionary<string, Tensor> Readout { get; }
    internal IReadOnlyDictionary<string, Tensor>? Appearance { get; }

    private ShardedSafeTensorSet Open(string[] paths, int count, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        ShardedSafeTensorSet file = ShardedSafeTensorSet.OpenFiles(paths);
        _files.Add(file);
        if (file.Inventory.Count != count)
            throw new InvalidDataException($"Expected {count} tensors in {paths[0]} and its shards.");
        return file;
    }

    private Dictionary<string, Tensor> Read(string[] paths, int count, DType type, CancellationToken cancel, bool mapWan = false) =>
        Read(Open(paths, count, cancel), "", count, type, cancel, mapWan);

    private Dictionary<string, Tensor> Read(ShardedSafeTensorSet file, string prefix, int count, DType type, CancellationToken cancel, bool mapWan = false)
    {
        Dictionary<string, Tensor> result = new(count, StringComparer.Ordinal);
        foreach ((string name, TensorLocation location) in file.Inventory)
        {
            cancel.ThrowIfCancellationRequested();
            if (!name.StartsWith(prefix, StringComparison.Ordinal))
                continue;
            string key = name[prefix.Length..];
            if (location.DType != type || location.ByteLength != type.ComputeByteCount(location.Shape.ElementCount))
                throw new InvalidDataException($"Invalid {type} tensor {key}.");
            string mapped = mapWan ? WanVideoCheckpointConverter.MapKey(key, fromOriginalNaming: true)
                ?? throw new InvalidDataException($"Unexpected PixRenderer tensor {key}.") : key;
            Tensor view = file.GetTensor(name);
            _views.Add(view);
            if (mapWan && (view.Shape.Rank == 1 || mapped.EndsWith("scale_shift_table", StringComparison.Ordinal) ||
                mapped is "role_embedding.weight" or "no_reference" or "no_structure"))
            {
                if (view.ElementCount > 48 * 44 * 80)
                    throw new InvalidDataException($"Oversized PixRenderer conditioning tensor {key}.");
                view = view.CastTo(DType.F32);
                _views.Add(view);
            }
            result.Add(mapped, view);
        }
        if (result.Count != count)
            throw new InvalidDataException($"Expected {count} tensors with prefix '{prefix}' in {file.Source}.");
        return result;
    }

    private static void ValidateTransformer(IReadOnlyDictionary<string, Tensor> weights)
    {
        const int dim = 3072;
        Require("role_embedding.weight", 6, dim);
        Require("no_reference", 1, 48, 1, 44, 80);
        Require("no_structure", 1, 48, 1, 44, 80);
        Require("patch_embedding.weight", dim, 48, 1, 2, 2);
        Require("patch_embedding.bias", dim);
        Require("scale_shift_table", 1, 2, dim);
        Linear("proj_out.basis_proj", 24576, dim);
        Linear("condition_embedder.text_embedder.linear_1", dim, 4096);
        Linear("condition_embedder.text_embedder.linear_2", dim, dim);
        Linear("condition_embedder.time_embedder.linear_1", dim, 256);
        Linear("condition_embedder.time_embedder.linear_2", dim, dim);
        Linear("condition_embedder.time_proj", dim * 6, dim);
        for (int i = 0; i < 30; i++)
        {
            string block = $"blocks.{i}.";
            Require(block + "scale_shift_table", 1, 6, dim);
            Require(block + "norm2.weight", dim);
            Require(block + "norm2.bias", dim);
            Linear(block + "ffn.net.0.proj", 14336, dim);
            Linear(block + "ffn.net.2", dim, 14336);
            for (int attention = 1; attention <= 2; attention++)
            {
                string prefix = $"{block}attn{attention}.";
                Require(prefix + "norm_q.weight", dim);
                Require(prefix + "norm_k.weight", dim);
                Linear(prefix + "to_q", dim, dim);
                Linear(prefix + "to_k", dim, dim);
                Linear(prefix + "to_v", dim, dim);
                Linear(prefix + "to_out.0", dim, dim);
            }
        }

        void Linear(string name, int output, int input)
        {
            Require(name + ".weight", output, input);
            Require(name + ".bias", output);
        }

        void Require(string name, params long[] shape) => CheckpointTensors.Require(weights, "PixRenderer", name, shape);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (Tensor view in _views)
            view.Dispose();
        _views.Clear();
        foreach (ShardedSafeTensorSet file in _files)
            file.Dispose();
        _files.Clear();
    }
}
