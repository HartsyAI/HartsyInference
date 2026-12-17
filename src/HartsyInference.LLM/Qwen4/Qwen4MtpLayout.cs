using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The draft (MTP) blocks a <c>qwen4exp</c> GGUF appends after the trunk: <c>block_count</c> counts them, and llama.cpp runs only
/// <c>block_count - nextn_predict_layers</c> blocks as the trunk. The draft block's tensors are never loaded, placed or charged to a device.</summary>
public static class Qwen4MtpLayout
{
    /// <summary>The draft blocks the file declares (<c>nextn_predict_layers</c>), 0 when it declares none.</summary>
    public static int DraftLayers(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        return Math.Max(0, metadata.GetInteger($"{Qwen4GgufArchitecture.Of(metadata)}.nextn_predict_layers"));
    }

    /// <summary>The blocks the trunk runs: <c>block_count</c> without the draft blocks.</summary>
    /// <exception cref="InvalidDataException">The draft blocks are as many as the file's blocks, or <c>block_count</c> is missing.</exception>
    public static int TrunkLayers(GgufMetadata metadata)
    {
        string architecture = Qwen4GgufArchitecture.Of(metadata);
        int blocks = metadata.GetInteger($"{architecture}.block_count");
        int trunk = blocks - DraftLayers(metadata);
        if (blocks < 1 || trunk < 1)
            throw new InvalidDataException($"The {architecture} GGUF has block_count {blocks} and nextn_predict_layers {DraftLayers(metadata)}; the trunk needs at least one block.");
        return trunk;
    }

    /// <summary>Whether a tensor belongs to a draft block: <c>blk.N.*</c> with N at or past <paramref name="trunkLayers"/>, or a <c>nextn.</c> tensor.</summary>
    public static bool IsDraftTensor(string name, int trunkLayers)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (name.StartsWith("nextn.", StringComparison.Ordinal) || name.Contains(".nextn.", StringComparison.Ordinal)) return true;
        if (!name.StartsWith("blk.", StringComparison.Ordinal)) return false;
        int dot = name.IndexOf('.', 4);
        return dot > 4 && int.TryParse(name.AsSpan(4, dot - 4), System.Globalization.NumberStyles.None, null, out int layer) && layer >= trunkLayers;
    }
}
