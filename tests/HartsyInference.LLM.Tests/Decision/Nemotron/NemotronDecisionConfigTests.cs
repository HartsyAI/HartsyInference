using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.Decision.Nemotron;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Nemotron;

/// <summary>The release's own <c>config.json</c> (quantization block removed) and <c>decision.json</c>, as nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 @ ef1a265d ships them.</summary>
public sealed class NemotronDecisionConfigTests
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron");

    private static string ConfigJson() => File.ReadAllText(Path.Combine(Fixtures, "config.json"));

    private static string DecisionJson() => File.ReadAllText(Path.Combine(Fixtures, "decision.json"));

    private static string Edited(string json, Action<JsonObject> edit)
    {
        JsonObject root = JsonNode.Parse(json)!.AsObject();
        edit(root);
        return root.ToJsonString();
    }

    [Fact]
    public void ReleaseFiles_ReadAsABidirectionalYarnTrunk()
    {
        NemotronDecisionConfig config = NemotronDecisionConfig.FromJson(ConfigJson(), DecisionJson());

        Assert.True(config.Trunk.Bidirectional);
        Assert.Equal(34, config.Trunk.NumLayers);
        Assert.Equal(4096, config.Trunk.HiddenSize);
        Assert.Equal(32, config.Trunk.NumHeads);
        Assert.Equal(8, config.Trunk.NumKvHeads);
        Assert.Equal(128, config.Trunk.HeadDim);
        Assert.Equal(131_072, config.Trunk.VocabSize);
        Assert.False(config.Trunk.TieWordEmbeddings);
        Assert.Equal(RopeScalingType.Yarn, config.Trunk.RopeScaling.Type);
        Assert.Equal(16.0, config.Trunk.RopeScaling.Factor);
        Assert.Equal(16_384.0, config.Trunk.RopeScaling.OriginalContextLength);
        Assert.True(config.Trunk.RopeScaling.TruncateYarnCorrectionRange);
        // mscale and mscale_all_dim are both 1, so HF's attention factor is the ratio of equal values: the cos/sin are not scaled.
        Assert.Equal(1.0, config.Trunk.RopeScaling.AttentionFactor, 12);
        Assert.Equal(16_384, config.UnscaledPositions);
    }

    [Fact]
    public void DecisionFile_GivesTheContract()
    {
        NemotronDecisionConfig config = NemotronDecisionConfig.FromJson(ConfigJson(), DecisionJson());

        Assert.Equal(100, config.ReadoutTokenId);
        Assert.Equal(101, config.StateEndTokenId);
        Assert.Equal(["false", "true"], config.NoulOptions);
        Assert.Equal(["A", "B"], config.Labels["noul"]);
        Assert.Equal(256, config.Labels["choice"].Length);
        Assert.Equal("KB", config.Labels["score"][^1]);
        Assert.Equal(1.0, config.Temperature["choice"]);
        Assert.Equal(512, config.MaxQuestions);
        Assert.Equal(131_072, config.MaxInputTokens);
        Assert.Equal(NemotronDecisionConfig.OwnQuestionLayout, config.AttentionLayout);
    }

    [Fact]
    public void ACausalConfig_IsRefused()
    {
        string json = Edited(ConfigJson(), r => r["is_causal"] = true);
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(json, DecisionJson()));
        Assert.Contains("is_causal", error.Message);
    }

    [Fact]
    public void ASlidingWindow_IsRefused()
    {
        string json = Edited(ConfigJson(), r => r["sliding_window"] = 4096);
        Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(json, DecisionJson()));
    }

    [Fact]
    public void AnotherArchitecture_IsRefused()
    {
        string json = Edited(ConfigJson(), r => r["architectures"] = new JsonArray("MistralForCausalLM"));
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(json, DecisionJson()));
        Assert.Contains("NemotronForDecision", error.Message);
    }

    [Fact]
    public void ANonYarnRope_IsRefused()
    {
        string json = Edited(ConfigJson(), r => r["rope_parameters"]!["rope_type"] = "default");
        Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(json, DecisionJson()));
    }

    [Fact]
    public void ReversedBooleanOptions_AreRefused()
    {
        string json = Edited(DecisionJson(), r => r["noul_options"] = new JsonArray("true", "false"));
        Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(ConfigJson(), json));
    }

    [Fact]
    public void ADuplicateLabel_IsRefused()
    {
        string json = Edited(DecisionJson(), r => r["labels"]!["noul"] = new JsonArray("A", "A"));
        Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(ConfigJson(), json));
    }

    [Fact]
    public void AReadoutTokenThatIsAlsoTheStateEnd_IsRefused()
    {
        string json = Edited(DecisionJson(), r => r["state_end_token_id"] = 100);
        Assert.Throws<HartsyInferenceException>(() => NemotronDecisionConfig.FromJson(ConfigJson(), json));
    }

    [Fact]
    public void TheArchitectureProbe_FindsOnlyTheDecisionModel()
    {
        Assert.True(NemotronDecisionPipeline.IsNemotronDecision(ConfigJson()));
        Assert.False(NemotronDecisionPipeline.IsNemotronDecision("""{"architectures":["Qwen3_5ForConditionalGeneration"]}"""));
        Assert.False(NemotronDecisionPipeline.IsNemotronDecision("{}"));
    }
}
