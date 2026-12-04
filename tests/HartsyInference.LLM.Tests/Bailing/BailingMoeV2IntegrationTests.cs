using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>Key coverage of the real Ming-Image text encoders, read from their safetensors headers only (no tensor data is loaded). Each check is
/// reported as skipped, with its reason, when its file is not on this machine.</summary>
[Trait("Category", "Integration")]
public sealed class BailingMoeV2IntegrationTests
{
    private const string Directory = @"E:\Models\Ming-Image\text_encoders";
    private const string W4A8 = "ming_image_0.2_ling_mini_2.0_w4a8.safetensors";
    private const string Int8 = "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors";

    /// <summary>The companion suffixes the mapper consumes with their weight, rather than mapping them on their own.</summary>
    private static readonly string[] Companions = [".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".weight_correction"];

    [RequiresFileFact(Directory, W4A8)]
    public void W4A8EveryTextKeyIsMappedOrIntentionallyUnused() => CheckEveryTextKey(W4A8);

    [RequiresFileFact(Directory, Int8)]
    public void Int8EveryTextKeyIsMappedOrIntentionallyUnused() => CheckEveryTextKey(Int8);

    [RequiresFileFact(Directory, W4A8)]
    public void W4A8AudioRoutersAreTheOnlyUnusedKeys() => CheckAudioOnly(W4A8);

    [RequiresFileFact(Directory, Int8)]
    public void Int8AudioRoutersAreTheOnlyUnusedKeys() => CheckAudioOnly(Int8);

    private static void CheckEveryTextKey(string file)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(Path.Combine(Directory, file));
        List<string> unmapped = [];
        int stacks = 0;
        foreach (string key in header.Tensors.Keys)
        {
            if (BailingMoeV2CheckpointMapper.Classify(key) != BailingMoeV2CheckpointMapper.KeyKind.Text) continue;
            if (Companions.Any(key.EndsWith)) continue;   // consumed with its weight by the mapper
            string name = key[BailingMoeV2CheckpointMapper.TextPrefix.Length..];
            if (name.Contains(".mlp.experts.", StringComparison.Ordinal))
            {
                stacks++;
                if (!name.EndsWith(".mlp.experts.gate_up_proj.weight", StringComparison.Ordinal)
                    && !name.EndsWith(".mlp.experts.down_proj.weight", StringComparison.Ordinal))
                    unmapped.Add(key);
                continue;
            }
            try
            {
                _ = BailingMoeV2CheckpointMapper.MapName(name);
            }
            catch (InvalidDataException)
            {
                unmapped.Add(key);
            }
        }
        Assert.Empty(unmapped);
        Assert.Equal(38, stacks);   // 19 MoE layers (layer 0 is dense), gate_up and down each
    }

    private static void CheckAudioOnly(string file)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(Path.Combine(Directory, file));
        string[] unused = header.Tensors.Keys.Where(k => BailingMoeV2CheckpointMapper.Classify(k) == BailingMoeV2CheckpointMapper.KeyKind.Unused).ToArray();
        Assert.All(unused, k => Assert.Contains(".mlp.audio_gate.", k));
    }
}
