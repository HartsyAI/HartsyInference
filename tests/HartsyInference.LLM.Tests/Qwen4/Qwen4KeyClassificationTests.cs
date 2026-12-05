using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The checkpoint key classifier, on the CPU lane with no weights: the trunk's keys and their quantized companions are needed, the vision
/// tower, the MTP drafter (<c>mtp.*</c>) and the further PLE shards are skipped by name, and anything else is unclassified.</summary>
public sealed class Qwen4KeyClassificationTests
{
    private static readonly string PleConfig = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny_ple", "model", "config.json");

    [Fact]
    public void MtpKeysAreSkippedByName()
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(PleConfig));
        string[] mtp = ["mtp.layers.0.eh_proj.weight", "mtp.layers.0.mlp.gate.weight", "mtp.norm.weight"];
        Qwen4ReferenceModel.KeyClassification c = Qwen4ReferenceModel.ClassifyKeys(cfg, mtp);
        Assert.Empty(c.Needed);
        Assert.Empty(c.Unclassified);
        Assert.Equal(mtp.OrderBy(k => k, StringComparer.Ordinal), c.Skipped.Select(s => s.Key));
        Assert.All(c.Skipped, s => Assert.Contains("MTP drafter", s.Reason));
    }

    [Fact]
    public void TrunkKeysAndTheirQuantizedCompanionsAreNeeded()
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(PleConfig));
        List<string> present = Qwen4ReferenceModel.RequiredTensorKeys(cfg).ToList();
        string q = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        present.AddRange([q + "_scale_inv", q + "_scale", q + "_scale_2"]);
        string expert = "model.language_model.layers.0.mlp.experts.3.down_proj.weight";
        present.AddRange([expert, expert + "_scale_inv"]);
        Qwen4ReferenceModel.KeyClassification c = Qwen4ReferenceModel.ClassifyKeys(cfg, present);
        Assert.Empty(c.Unclassified);
        Assert.Contains(q + "_scale_inv", c.Needed);
        Assert.Contains(expert + "_scale_inv", c.Needed);
    }

    [Fact]
    public void VisionAndPleShardKeysAreSkippedAndUnknownKeysAreReported()
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(PleConfig));
        string[] keys =
        [
            "model.visual.blocks.0.attn.qkv.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight",
            "model.language_model.layers.1.something_new.weight",
        ];
        Qwen4ReferenceModel.KeyClassification c = Qwen4ReferenceModel.ClassifyKeys(cfg, keys);
        Assert.Equal(2, c.Skipped.Count);
        Assert.Equal(new[] { "model.language_model.layers.1.something_new.weight" }, c.Unclassified);
    }
}
