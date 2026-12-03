using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>What an Ergo checkpoint needs on a device, read from its safetensors headers alone (no tensor is read): bytes per layer, the head that only the last stage holds, and the embedding the host gathers from.
/// Layers differ a great deal (the dense first layer is a seventh of a MoE layer), so placement is planned from these figures, not from an average.</summary>
/// <param name="Layers">Device bytes of each layer, in order.</param>
/// <param name="HeadBytes">The output head and the final norm.</param>
/// <param name="HostBytes">The token embedding, which stays on the host.</param>
public sealed record ErgoLayerBytes(IReadOnlyList<long> Layers, long HeadBytes, long HostBytes)
{
    /// <summary>Every device byte: the layers and the head.</summary>
    public long DeviceBytes => Layers.Sum() + HeadBytes;

    /// <summary>Reads the figures for <paramref name="directory"/>. The router is stored BF16 and read as F32, so its bytes count twice; with <paramref name="widenToF32"/> every BF16 matrix counts twice.</summary>
    /// <exception cref="InvalidDataException">The directory does not hold every layer the config names.</exception>
    public static ErgoLayerBytes Read(string directory, ErgoHfConfig config, bool widenToF32 = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ArgumentNullException.ThrowIfNull(config);
        using ShardedSafeTensorSet shards = ShardedSafeTensorSet.OpenIndex(directory);
        long[] layers = new long[config.NumHiddenLayers];
        long head = 0, host = 0;
        foreach ((string name, TensorLocation location) in shards.Inventory)
        {
            long bytes = location.ByteLength;
            bool bf16 = location.DType == HartsyInference.Core.Tensors.DType.BF16;
            if (name == "tok_embeddings.weight") { host += bytes; continue; }
            if (name == "output.weight" || name == "norm.weight") { head += bf16 && widenToF32 ? 2 * bytes : bytes; continue; }
            if (!name.StartsWith("layers.", StringComparison.Ordinal)) continue;
            int dot = name.IndexOf('.', 7);
            if (dot < 0 || !int.TryParse(name.AsSpan(7, dot - 7), out int layer) || layer < 0 || layer >= layers.Length) continue;
            bool router = name.EndsWith(".feed_forward.gate_kernel", StringComparison.Ordinal);
            layers[layer] += bf16 && (router || widenToF32) ? 2 * bytes : bytes;
        }
        for (int i = 0; i < layers.Length; i++)
            if (layers[i] == 0) throw new InvalidDataException($"The checkpoint in '{directory}' holds no tensor for layer {i}.");
        return new ErgoLayerBytes(layers, head, host);
    }
}
