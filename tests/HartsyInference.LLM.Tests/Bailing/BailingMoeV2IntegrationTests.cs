using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>Key coverage of the real Ming-Image text encoders, read from their safetensors headers only (no tensor data is loaded). Each file is skipped
/// when it is not on this machine.</summary>
[Trait("Category", "Integration")]
public sealed class BailingMoeV2IntegrationTests
{
    private const string TextEncoderDirectory = @"E:\Models\Ming-Image\text_encoders";

    /// <summary>The companion suffixes the mapper consumes with their weight, rather than mapping them on their own.</summary>
    private static readonly string[] Companions = [".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".weight_correction"];

    [Theory]
    [InlineData("ming_image_0.2_ling_mini_2.0_w4a8.safetensors")]
    [InlineData("ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors")]
    public void EveryTextKeyOfTheRealHeaderIsMappedOrIntentionallyUnused(string file)
    {
        string path = Path.Combine(TextEncoderDirectory, file);
        if (!File.Exists(path)) return;   // skipped cleanly on machines without the weights

        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        List<string> unmapped = [];
        int stacks = 0, layers = 0;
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
            if (name.StartsWith("layers.", StringComparison.Ordinal)) layers++;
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
        Assert.True(layers > 0);
    }

    [Theory]
    [InlineData("ming_image_0.2_ling_mini_2.0_w4a8.safetensors")]
    [InlineData("ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors")]
    public void AudioRoutersAreTheOnlyUnusedTextKeys(string file)
    {
        string path = Path.Combine(TextEncoderDirectory, file);
        if (!File.Exists(path)) return;

        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        string[] unused = header.Tensors.Keys.Where(k => BailingMoeV2CheckpointMapper.Classify(k) == BailingMoeV2CheckpointMapper.KeyKind.Unused).ToArray();
        Assert.All(unused, k => Assert.Contains(".mlp.audio_gate.", k));
    }
}
