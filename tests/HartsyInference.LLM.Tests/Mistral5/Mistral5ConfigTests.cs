using HartsyInference.Core.Moe;
using HartsyInference.LLM.Models.Mistral5;
using Xunit;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5ConfigTests
{
    private const string Params = """
        {
          "dim": 32, "hidden_dim": 64, "vocab_size": 256,
          "max_position_embeddings": 512, "n_layers": 5,
          "n_heads": 4, "n_kv_heads": 1, "head_dim": 8, "norm_eps": 0.00001,
          "layer_naming_convention": "megatron", "nope": "nope",
          "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16,
          "hybrid_layer_pattern": "M-*EM",
          "dsa": {"n_heads": 2, "head_dim": 8, "topk": 32, "sharing": "off,off,full,off,off"},
          "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 4,
            "conv_kernel_size": 4, "num_householder": 3, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": DECAY}
          },
          "moe": {
            "num_experts": 16, "num_experts_per_tok": 3, "expert_hidden_dim": 64, "expert_latent_dim": 32,
            "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4",
            "router_bias_space": "BIAS"
          },
          "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        }
        """;

    [Theory]
    [InlineData("score", "null", SelectionBiasSpace.Score, null)]
    [InlineData("logit", "-20", SelectionBiasSpace.Logit, -20f)]
    public void RetainsVariantBiasAndSeparatesCheckpointSlots(string bias, string decay,
        SelectionBiasSpace expectedBias, float? expectedFloor)
    {
        Mistral5Config config = Parse(bias, decay);
        Assert.Equal(expectedBias, config.RouterBiasSpace);
        Assert.Equal(expectedFloor, config.DeltaDecayFloor);
        Assert.Equal(3, config.Blocks.Count);
        Assert.Equal(new Mistral5Block(0, 1, true, false, false), config.Blocks[0]);
        Assert.Equal(new Mistral5Block(2, 3, false, true, true), config.Blocks[1]);
        Assert.Equal(new Mistral5Block(4, null, true, false, false), config.Blocks[2]);
        Assert.Equal(1, config.Blocks[0].FeedForwardWeightSlot);
        Assert.Equal(2, config.Blocks[1].FeedForwardWeightSlot);
        Assert.Null(config.Blocks[2].FeedForwardWeightSlot);
    }

    [Fact]
    public void RejectsAnOrphanFeedForwardSlot()
    {
        string json = Params.Replace("BIAS", "score", StringComparison.Ordinal).Replace("DECAY", "null", StringComparison.Ordinal)
            .Replace("M-*EM", "--*EM", StringComparison.Ordinal);
        Assert.Throws<InvalidDataException>(() => Mistral5Config.Parse(json));
    }

    private static Mistral5Config Parse(string bias, string decay)
        => Mistral5Config.Parse(Params.Replace("BIAS", bias, StringComparison.Ordinal).Replace("DECAY", decay, StringComparison.Ordinal));
}
