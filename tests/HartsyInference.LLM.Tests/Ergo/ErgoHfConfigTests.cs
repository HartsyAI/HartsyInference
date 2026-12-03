using System.Text.Json.Nodes;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Models.Ergo;

namespace HartsyInference.LLM.Tests.Ergo;

/// <summary>The Ergo config reader against both released <c>config.json</c> files and against every layout it must refuse.</summary>
public sealed class ErgoHfConfigTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", name);

    private static ErgoHfConfig Load(string variant) => ErgoHfConfig.Load(Fixture($"{variant}.config.json"));

    private static string Mutated(Action<JsonObject> edit)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(Fixture("mxfp4.config.json")))!.AsObject();
        edit(root);
        return root.ToJsonString();
    }

    [Theory]
    [InlineData("mxfp4", ErgoQuantization.Mxfp4)]
    [InlineData("bf16", ErgoQuantization.None)]
    public void ReleasedConfigs_ReadTheShippedValues(string variant, ErgoQuantization quantization)
    {
        ErgoHfConfig c = Load(variant);

        Assert.Equal(quantization, c.Quantization);
        Assert.Equal(64, c.NumHiddenLayers);
        Assert.Equal(8192, c.HiddenSize);
        Assert.Equal(64, c.NumAttentionHeads);
        Assert.Equal(8, c.NumKeyValueHeads);
        Assert.Equal(128, c.HeadDim);
        Assert.Equal(262144, c.VocabSize);
        Assert.Equal(1_048_576, c.MaxPositionEmbeddings);
        Assert.Equal(1e-12, c.RmsNormEps);
        Assert.Equal(1_000_000d, c.RopeTheta);
        Assert.Equal(512, c.SlidingWindow);
        Assert.Equal(4, c.GlobalAttentionEveryNLayers);
        Assert.Equal(1, c.NumDenseBlocks);
        Assert.Equal(32768, c.FirstDenseIntermediateSize);
        Assert.Equal(256, c.NumExperts);
        Assert.Equal(8, c.NumExpertsPerTok);
        Assert.Equal(4096, c.MoeIntermediateSize);
        Assert.Equal(8192, c.SharedIntermediateSize);
        Assert.Equal(Math.Sqrt(8d), c.RoutedScalingFactor, 15);
        Assert.Equal(10240, c.QkvRows);
        Assert.Equal(8192, c.QDim);
    }

    [Fact]
    public void LayerSchedule_IsGlobalOnEveryFourthLayerAndDenseOnlyFirst()
    {
        ErgoHfConfig c = Load("mxfp4");

        int[] global = [.. Enumerable.Range(0, c.NumHiddenLayers).Where(c.IsGlobalLayer)];
        Assert.Equal(Enumerable.Range(0, 16).Select(static i => (4 * i) + 3), global);
        Assert.Equal(16, c.GlobalLayerCount);
        Assert.False(c.IsMoeLayer(0));
        Assert.All(Enumerable.Range(1, 63), i => Assert.True(c.IsMoeLayer(i)));
    }

    [Fact]
    public void SlidingWindowAlias_IsAccepted()
    {
        ErgoHfConfig c = ErgoHfConfig.Parse(Mutated(static r =>
        {
            r.Remove("local_attention_window");
            r["sliding_window"] = 256;
        }));

        Assert.Equal(256, c.SlidingWindow);
    }

    [Fact]
    public void ExplicitLayerTypesThatMatchTheSchedule_AreAccepted()
    {
        string json = Mutated(static r =>
        {
            r["layer_types"] = new JsonArray([.. Enumerable.Range(0, 64).Select(static i => (JsonNode)((i + 1) % 4 == 0 ? "full_attention" : "sliding_attention"))]);
            r["mlp_layer_types"] = new JsonArray([.. Enumerable.Range(0, 64).Select(static i => (JsonNode)(i == 0 ? "dense" : "sparse"))]);
        });

        Assert.Equal(64, ErgoHfConfig.Parse(json).NumHiddenLayers);
    }

    public static TheoryData<string, string, Action<JsonObject>> Refusals() => new()
    {
        { "wrong model_type", "model_type", static r => r["model_type"] = "llama" },
        { "latent MoE", "moe_latent_size", static r => r["moe_latent_size"] = 1024 },
        { "scaled global logits", "global_attention_scale", static r => r["global_attention_scale"] = 1.5 },
        { "other routing method", "moe_routing_method", static r => r["moe_routing_method"] = "softmax_topk" },
        { "other balance strategy", "moe_load_balance_strategy", static r => r["moe_load_balance_strategy"] = "aux_loss" },
        { "expert norm off", "moe_expert_output_rms_norm", static r => r["moe_expert_output_rms_norm"] = false },
        { "tied embeddings", "tie_word_embeddings", static r => r["tie_word_embeddings"] = true },
        { "rope scaling", "rope scaling", static r => r["rope_scaling"] = new JsonObject { ["rope_type"] = "yarn", ["factor"] = 4.0 } },
        { "other quantization", "mxfp8", static r => r["quantization_config"] = new JsonObject { ["quant_method"] = "mxfp8" } },
        { "head_dim disagrees", "head_dim", static r => r["head_dim"] = 64 },
        { "heads not a multiple", "num_key_value_heads", static r => r["num_key_value_heads"] = 7 },
        { "no layers", "num_hidden_layers", static r => r["num_hidden_layers"] = 0 },
        { "top-k above experts", "num_experts_per_tok", static r => r["num_experts_per_tok"] = 300 },
        { "dense blocks cover the stack", "num_dense_blocks", static r => r["num_dense_blocks"] = 64 },
        { "zero window", "local_attention_window", static r => r["local_attention_window"] = 0 },
        { "MXFP4 width not a block multiple", "multiples of 32", static r => r["moe_intermediate_size"] = 4100 },
        { "missing hidden_size", "hidden_size", static r => r.Remove("hidden_size") },
        { "layer_types off schedule", "layer_types[3]", static r => r["layer_types"] = new JsonArray([.. Enumerable.Range(0, 64).Select(static _ => (JsonNode)"sliding_attention")]) },
        { "dense layer after a sparse one", "mlp_layer_types[2]", static r => r["mlp_layer_types"] = new JsonArray([.. Enumerable.Range(0, 64).Select(static i => (JsonNode)(i is 0 or 2 ? "dense" : "sparse"))]) },
    };

    [Theory]
    [MemberData(nameof(Refusals))]
    public void UnsupportedLayouts_AreRefusedByName(string label, string field, Action<JsonObject> edit)
    {
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(Mutated(edit)));

        Assert.True(ex.Message.Contains(field, StringComparison.Ordinal), $"{label}: '{ex.Message}' does not name '{field}'.");
    }

    [Fact]
    public void InvalidJson_IsRefused()
    {
        Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse("{ not json"));
    }

    [Fact]
    public void RopeTheta_ComesFromRopeParametersFlatOrKeyedByLayerType_BeforeTheTopLevelValue()
    {
        string flat = Mutated(static r =>
        {
            r.Remove("rope_theta");
            r["rope_parameters"] = new JsonObject { ["rope_type"] = "default", ["rope_theta"] = 500000.0 };
        });
        string nested = Mutated(static r =>
        {
            r.Remove("rope_theta");
            r["rope_parameters"] = new JsonObject
            {
                ["sliding_attention"] = new JsonObject { ["rope_type"] = "default", ["rope_theta"] = 250000.0 },
                ["full_attention"] = null,
            };
        });

        Assert.Equal(500000d, ErgoHfConfig.Parse(flat).RopeTheta);
        Assert.Equal(250000d, ErgoHfConfig.Parse(nested).RopeTheta);
    }

    [Fact]
    public void NestedRopeParameters_WithScalingOrARopeOnGlobalLayers_AreRefused()
    {
        string scaled = Mutated(static r => r["rope_parameters"] = new JsonObject
        {
            ["sliding_attention"] = new JsonObject { ["rope_type"] = "yarn", ["factor"] = 4.0 },
            ["full_attention"] = null,
        });
        string globalRope = Mutated(static r => r["rope_parameters"] = new JsonObject
        {
            ["sliding_attention"] = new JsonObject { ["rope_type"] = "default" },
            ["full_attention"] = new JsonObject { ["rope_type"] = "default" },
        });

        Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(scaled));
        Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(globalRope));
    }

    [Fact]
    public void ATrimmedConfig_TakesTheReferenceDefaultNormEpsilon()
    {
        ErgoHfConfig c = ErgoHfConfig.Parse(Mutated(static r => r.Remove("rms_norm_eps")));

        Assert.Equal(1e-12, c.RmsNormEps);
    }

    [Theory]
    [InlineData("[]")]
    [InlineData("5")]
    [InlineData("\"ergo\"")]
    public void ARootThatIsNotAnObject_IsRefusedByName(string json)
    {
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(json));

        Assert.Contains("Ergo config", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LayerTypesThatAreNotStrings_AreRefusedByName()
    {
        string json = Mutated(static r => r["layer_types"] = new JsonArray(1, 2));

        Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(json));
    }

    [Theory]
    [InlineData("vocab_size")]
    [InlineData("max_position_embeddings")]
    [InlineData("moe_intermediate_size")]
    [InlineData("shared_intermediate_size")]
    [InlineData("first_dense_intermediate_size")]
    [InlineData("num_hidden_layers")]
    public void AZeroSize_IsRefusedByName(string field)
    {
        string json = Mutated(r => r[field] = 0);

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ErgoHfConfig.Parse(json));

        Assert.Contains(field, ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void NoDenseBlocks_NeedNoDenseWidth()
    {
        ErgoHfConfig c = ErgoHfConfig.Parse(Mutated(static r =>
        {
            r["num_dense_blocks"] = 0;
            r.Remove("first_dense_intermediate_size");
        }));

        Assert.Equal(0, c.NumDenseBlocks);
        Assert.True(c.IsMoeLayer(0));
    }
}
